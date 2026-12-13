"""Finish one repeatedly short-read SA-V archive using bounded parallel ranges.

Shares the main downloader lock/status and preserves its verified shard history.
Run only after confirming the original downloader has stopped.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
from training.scripts.download_sav import select_files,read_checksums,disk_bytes


def fetch(url,start,end,total):
    for attempt in range(8):
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=60) as response:
                expected=f'bytes {start}-{end}/{total}'
                if response.status!=206 or response.headers.get('Content-Range')!=expected:
                    raise ValueError('Incorrect range response')
                data=response.read(end-start+1)
                if len(data)!=end-start+1:raise IOError('Short range response')
                return data
        except Exception:
            if attempt==7:raise
            time.sleep(min(20,2**attempt))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--file',required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--chunk-mib',type=int,default=16)
    args=p.parse_args();root=args.root.resolve()
    if args.workers<1 or args.chunk_mib<1:p.error('workers and chunk size must be positive')
    lock=(root/'.download.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=select_files(json.loads((root/'manifest.json').read_text()))
    row=next(r for r in rows if r['file_name']==args.file)
    hashes=read_checksums(root);state=json.loads((root/'status.json').read_text())
    state.update(pid=os.getpid(),state='running',range_mode=True)
    name=args.file;part=root/'archives'/(name+'.part');final=root/'archives'/name
    def report(**fields):
        state['files'].setdefault(name,{}).update(fields);state['updated']=time.time()
        temp=root/'status.json.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(root/'status.json')
    try:
        offset=part.stat().st_size if part.exists() else 0
        if final.exists() or offset>row['bytes']:raise ValueError('Unexpected existing archive state')
        report(state='downloading',bytes=offset,transport='parallel bounded ranges')
        chunk=args.chunk_mib*1024*1024
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, part.open('ab') as out:
            while offset<row['bytes']:
                ranges=[(start,min(start+chunk,row['bytes'])-1) for start in
                        range(offset,min(offset+chunk*args.workers,row['bytes']),chunk)]
                futures=[pool.submit(fetch,row['cdn_link'],start,end,row['bytes']) for start,end in ranges]
                # Bounded in-flight memory; commit each returned chunk in file order.
                for (start,end),future in zip(ranges,futures):
                    data=future.result();assert start==offset
                    out.write(data);offset+=len(data)
                out.flush();report(state='downloading',bytes=offset)
        report(state='verifying',bytes=offset)
        h=hashlib.sha256()
        with part.open('rb') as source:
            while data:=source.read(8*1024*1024):h.update(data)
        if h.hexdigest()!=hashes[name]:raise ValueError('Whole-archive SHA256 mismatch')
        part.replace(final);report(state='verified',bytes=offset,sha256=h.hexdigest())
        if all(state['files'].get(r['file_name'],{}).get('state')=='verified' for r in rows):
            state['state']='complete';state['actual_disk_bytes']=disk_bytes(root)
        report()
    except BaseException as error:
        state.update(state='failed',error=type(error).__name__);report();raise

if __name__=='__main__':main()
