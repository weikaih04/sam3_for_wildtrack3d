"""Verify/extract standard SA-V shards and build an MP4 training manifest.

Can follow download_sav.py concurrently. Archives are removed only after SHA256
verification, complete extraction and durable per-file SHA256 receipts.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
from training.scripts.download_sav import select_files, read_checksums, disk_bytes


def atomic_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()


def extract_one(root, row, expected_sha, cap):
    name=row['file_name']; archive=root/'archives'/name
    dest=root/'extracted'/name.removesuffix('.tar')
    receipt=root/'receipts'/(name+'.json');receipt.parent.mkdir(exist_ok=True)
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['archive_sha256']!=expected_sha:raise ValueError('Receipt source mismatch')
        for entry in old['files']:
            path=root/entry['path']
            if not path.is_file() or path.stat().st_size!=entry['bytes']:
                raise ValueError(f'Incomplete extracted shard: {name}')
        if archive.exists():
            if sha256(archive) != expected_sha:
                raise ValueError(f'Archive checksum mismatch during recovery: {name}')
            archive.unlink()
        return old
    if archive.stat().st_size!=row['bytes'] or sha256(archive)!=expected_sha:
        raise ValueError(f'Archive verification failed: {name}')
    # tar is uncompressed; payload bytes cannot exceed its archive size.
    # Reserve a full second copy plus block/metadata allowance before extraction.
    if disk_bytes(root)+row['bytes']+2_000_000_000>cap:
        raise ValueError('Insufficient remaining storage budget for extraction')
    stage=root/'.extracting'/name.removesuffix('.tar')
    if stage.exists():shutil.rmtree(stage)  # only our incomplete shard staging
    stage.mkdir(parents=True)
    entries=[];seen=set();payload=0
    with tarfile.open(archive,'r|',bufsize=4*1024*1024) as tar:
        for member in tar:
            rel=PurePosixPath(member.name)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe tar member')
            if member.isdir():continue
            if not member.isfile():raise ValueError('Unsupported tar member type')
            if str(rel) in seen:raise ValueError('Duplicate tar member')
            seen.add(str(rel));payload+=member.size
            if payload>row['bytes']:raise ValueError('Payload exceeds declared archive size')
            target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256();count=0
            with tar.extractfile(member) as source, target.open('wb') as out:
                while b:=source.read(4*1024*1024):out.write(b);h.update(b);count+=len(b)
            if count!=member.size:raise IOError('Short tar member')
            entries.append(dict(path=str((dest/rel).relative_to(root)),bytes=count,sha256=h.hexdigest()))
    if dest.exists():
        # Recover interruption between the directory rename and receipt write.
        for entry in entries:
            path = root/entry['path']
            if not path.is_file() or path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
                raise ValueError(f'Unreceipted destination differs: {dest}')
        shutil.rmtree(stage)
    else:
        dest.parent.mkdir(exist_ok=True);stage.replace(dest)
    record=dict(archive=name,archive_sha256=expected_sha,archive_bytes=row['bytes'],
                extracted_bytes=payload,files=entries,verified_at=time.time())
    atomic_json(receipt,record)
    archive.unlink()
    return record


def index_train(root, records):
    videos=[];excluded=[];manual_total=0
    index_dir=root/'shard_indexes';index_dir.mkdir(exist_ok=True)
    for record in records:
        if record['archive'] in ['sav_val.tar','sav_test.tar']:continue
        cache=index_dir/(record['archive']+'.json')
        if cache.exists():
            index=json.loads(cache.read_text())
            if index['archive_sha256']!=record['archive_sha256']:raise ValueError('Index source mismatch')
        else:
            index=dict(archive_sha256=record['archive_sha256'],videos=[],excluded=[],manual_masklets=0)
            paths={entry['path'] for entry in record['files']}
            for path in sorted(paths):
                if not path.endswith('.mp4'):continue
                manual=path.removesuffix('.mp4')+'_manual.json'
                if manual not in paths:raise ValueError(f'Missing manual annotation: {path}')
                with (root/manual).open() as f:ann=json.load(f)
                rows=ann['masklet'];n=ann['masklet_num'];index['manual_masklets']+=n
                if any(row is not None and len(row)!=n for row in rows):
                    raise ValueError(f'Inconsistent masklet IDs: {manual}')
                valid=sum(row is not None and len(row)>0 and None not in row for row in rows)
                item=dict(video_id=Path(path).stem,video=path,manual=manual,split='train',
                          annotated_frames=len(rows),usable_frames=valid,manual_masklets=n)
                if valid<8:index['excluded'].append(dict(**item,reason='fewer than 8 fully annotated frames'))
                else:index['videos'].append(item)
            atomic_json(cache,index)
        videos.extend(index['videos']);excluded.extend(index['excluded']);manual_total+=index['manual_masklets']
    ids=[v['video_id'] for v in videos+excluded]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate video IDs across train shards')
    videos.sort(key=lambda item:item['video_id'])
    excluded.sort(key=lambda item:item['video_id'])
    temp=root/'train.jsonl.tmp';temp.write_text(''.join(json.dumps(v)+'\n' for v in videos));temp.replace(root/'train.jsonl')
    atomic_json(root/'excluded_train.json',excluded)
    return dict(train_videos=len(ids),training_ready_videos=len(videos),excluded_videos=len(excluded),manual_masklets=manual_total)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--max-bytes',type=int,default=1_000_000_000_000)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();root=args.root.resolve()
    if args.workers < 1: parser.error("workers must be positive")
    lock=(root/'.extract.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=select_files(json.loads((root/'manifest.json').read_text()));hashes=read_checksums(root)
    status=dict(pid=os.getpid(),state='running',started=time.time(),shards={})
    atomic_json(root/'preparation.json',status)
    records=[];remaining=rows[:];active={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while remaining or active:
            for row in remaining[:]:
                if len(active)>=args.workers:break
                name=row['file_name']
                if not (root/'archives'/name).exists() and not (root/'receipts'/(name+'.json')).exists():continue
                future=pool.submit(extract_one,root,row,hashes[name],args.max_bytes)
                active[future]=name;remaining.remove(row)
            status['active_archives']=list(active.values())
            atomic_json(root/'preparation.json',status)
            if active:
                done,_=concurrent.futures.wait(active,timeout=10,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    name=active.pop(future);record=future.result();records.append(record)
                    status['shards'][name]=dict(state='extracted',files=len(record['files']),bytes=record['extracted_bytes'])
                    status['updated']=time.time();status.update(index_train(root,records))
                    atomic_json(root/'preparation.json',status)
            else:
                dl=json.loads((root/'status.json').read_text())
                if dl['state']=='failed':raise RuntimeError('Downloader failed; remaining shards unavailable')
                if dl['state']=='complete':raise RuntimeError('Downloader complete but shard files are missing')
                time.sleep(20)
    if status['train_videos']!=50583:raise ValueError(f"Expected 50,583 training videos: {status['train_videos']}")
    if status['manual_masklets']!=190316:raise ValueError('Manual masklet count differs from official release')
    status['actual_disk_bytes']=disk_bytes(root)
    if status['actual_disk_bytes']>args.max_bytes:raise ValueError('Storage cap exceeded')
    status['state']='complete';status['finished']=time.time();atomic_json(root/'preparation.json',status)

if __name__=='__main__':
    try: main()
    except Exception as error:
        import sys
        if '--root' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--root')+1])/'preparation.json'
            if path.exists():
                status=json.loads(path.read_text())
                status.update(state='failed',error=type(error).__name__,updated=time.time())
                atomic_json(path,status)
        raise
