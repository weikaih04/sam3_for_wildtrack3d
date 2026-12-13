"""Audit complete prepared SA-V against source checksums and extracted-file receipts."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
from training.scripts.download_sav import select_files,read_checksums


def count_unverified_bytes(root, verified_paths):
    """Reuse stat results from content verification; still count every extra file."""
    extra = 0
    seen = set()
    for parent, _, names in os.walk(root):
        for name in names:
            path = Path(parent)/name
            relative = str(path.relative_to(root))
            if relative in verified_paths:
                seen.add(relative)
                continue
            info = path.stat()
            extra += max(info.st_size, info.st_blocks*512)
    if seen != verified_paths:
        raise ValueError("A verified file disappeared before the final space audit")
    return extra


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--max-bytes',type=int,default=1_000_000_000_000)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.root.resolve();start=time.time()
    prep=json.loads((root/'preparation.json').read_text())
    validation=json.loads((root/'validation.json').read_text())
    if prep['state']!='complete' or validation['state']!='passed' or not validation['preparation_complete']:
        raise ValueError('Preparation and full-dataset sample validation must complete first')
    rows=select_files(json.loads((root/'manifest.json').read_text()));hashes=read_checksums(root)
    entries=[]
    for row in rows:
        record=json.loads((root/'receipts'/(row['file_name']+'.json')).read_text())
        if record['archive_sha256']!=hashes[row['file_name']] or record['archive_bytes']!=row['bytes']:
            raise ValueError('Receipt does not match official archive')
        if sum(e['bytes'] for e in record['files'])!=record['extracted_bytes']:
            raise ValueError('Receipt payload byte count mismatch')
        entries.extend(record['files'])
    if len({e['path'] for e in entries})!=len(entries):raise ValueError('Duplicate extracted paths')
    def verify(entry):
        path=(root/entry['path']).resolve()
        info=path.stat()
        if not path.is_relative_to(root/'extracted') or not path.is_file() or info.st_size!=entry['bytes']:
            raise ValueError(f'Missing or incorrect file: {entry["path"]}')
        h=hashlib.sha256()
        with path.open('rb') as f:
            while b:=f.read(8*1024*1024):h.update(b)
        if h.hexdigest()!=entry['sha256']:raise ValueError(f'Checksum mismatch: {entry["path"]}')
        return max(info.st_size,info.st_blocks*512)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        verified_disk_bytes=sum(pool.map(verify,entries))
    train=[json.loads(line) for line in (root/'train.jsonl').read_text().splitlines()]
    excluded=json.loads((root/'excluded_train.json').read_text())
    ids=[r['video_id'] for r in train+excluded]
    if len(ids)!=50583 or len(set(ids))!=50583:raise ValueError('Training video coverage mismatch')
    if sum(r['manual_masklets'] for r in train+excluded)!=190316:raise ValueError('Manual annotation coverage mismatch')
    if any(r['split']!='train' for r in train+excluded):raise ValueError('Non-training split in manifest')
    disk=verified_disk_bytes+count_unverified_bytes(root,{entry['path'] for entry in entries})
    if disk>args.max_bytes:raise ValueError('Storage limit exceeded')
    result=dict(state='passed',archive_count=len(rows),official_archive_bytes=sum(r['bytes'] for r in rows),
                verified_extracted_files=len(entries),verified_extracted_bytes=sum(e['bytes'] for e in entries),
                training_videos=len(train),excluded_videos=len(excluded),total_training_videos=len(ids),
                sampled_videos=len(validation['tested_videos']),actual_disk_bytes=disk,max_bytes=args.max_bytes,
                seconds=time.time()-start,finished=time.time())
    (root/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
