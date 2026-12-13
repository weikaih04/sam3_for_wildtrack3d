"""Download standard SA-V archives with SHA-256 verification and a storage cap.

The input manifest contains file_name, cdn_link, bytes from Meta's download list
and HEAD responses. Run on a compute node; signed URLs stay outside the repository.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request

STANDARD = re.compile(r'sav_(?:\d{3}|val|test)\.tar$')


def select_files(rows):
    selected = [r for r in rows if STANDARD.fullmatch(r['file_name'])]
    expected = {f'sav_{i:03d}.tar' for i in range(56)} | {'sav_val.tar','sav_test.tar'}
    names = [r['file_name'] for r in selected]
    if len(names) != len(set(names)) or set(names) != expected:
        raise ValueError('Manifest must contain exactly all 56 train archives plus val/test')
    if any(not isinstance(r['bytes'],int) or r['bytes'] <= 0 for r in selected):
        raise ValueError('Every archive needs a positive verified byte size')
    return selected


def read_checksums(root):
    values = {}
    for p in root.glob('sav_sha256sum.chk*'):
        for line in p.read_text().splitlines():
            fields = line.split()
            if len(fields) != 2 or not re.fullmatch('[0-9a-f]{64}',fields[0]): continue
            name = Path(fields[1].lstrip('*')).name
            if name in values and values[name] != fields[0]:
                raise ValueError(f'Conflicting checksums for {name}')
            values[name] = fields[0]
    return values


def disk_bytes(root):
    # Extraction concurrently renames staging directories and removes checked tars.
    total = 0
    for parent, _, names in os.walk(root):
        for name in names:
            try:
                info = (Path(parent)/name).stat()
            except FileNotFoundError:
                continue
            total += max(info.st_size, info.st_blocks*512)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--max-bytes', type=int, default=1_000_000_000_000)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    root = args.root.resolve(); root.mkdir(parents=True,exist_ok=True)
    lockfile = (root/'.download.lock').open('w')
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows = select_files(json.loads((root/'manifest.json').read_text()))
    hashes = read_checksums(root)
    missing = [r['file_name'] for r in rows if r['file_name'] not in hashes]
    if missing: raise ValueError(f'Missing official SHA256: {missing}')
    archives = root/'archives'; archives.mkdir(exist_ok=True)
    # Reserve all final bytes before starting any worker, including existing partials.
    managed = {archives/(r['file_name']+suffix) for r in rows for suffix in ['', '.part']}
    existing = sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in managed if p.exists())
    final_bytes = sum(r['bytes'] for r in rows)
    reserve = 1_000_000_000  # metadata, block rounding and logs
    if disk_bytes(root)-existing+final_bytes+reserve > args.max_bytes:
        raise ValueError('Selected dataset plus existing files exceeds storage cap')
    guard = threading.Lock()
    next_space_scan = [0.0]
    status = dict(pid=os.getpid(),state='running',started=time.time(),max_bytes=args.max_bytes,
                  expected_bytes=final_bytes,expected_archives=len(rows),files={})
    def report(name=None, **fields):
        with guard:
            if name is not None: status['files'].setdefault(name,{}).update(fields)
            status['updated'] = time.time()
            temp = root/'status.json.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(root/'status.json')
    def download(row):
        name = row['file_name']; size=row['bytes']; final=archives/name; part=archives/(name+'.part')
        report(name,state='verifying' if final.exists() else 'downloading',bytes=0)
        receipt = root/'receipts'/(name+'.json')
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record['archive_sha256'] != hashes[name] or record['archive_bytes'] != size:
                raise ValueError(f'Extraction receipt source mismatch: {name}')
            for entry in record['files']:
                path = (root/entry['path']).resolve()
                if not path.is_relative_to(root/'extracted') or not path.is_file() or path.stat().st_size != entry['bytes']:
                    raise ValueError(f'Incomplete extracted archive: {name}')
                h = hashlib.sha256()
                with path.open('rb') as f:
                    while b := f.read(8*1024*1024): h.update(b)
                if h.hexdigest() != entry['sha256']:
                    raise ValueError(f'Extracted file checksum mismatch: {name}')
            report(name,state='verified',bytes=size,sha256=hashes[name],storage='extracted')
            return
        if final.exists():
            if final.stat().st_size != size: raise ValueError(f'Wrong existing final size: {name}')
            h=hashlib.sha256()
            with final.open('rb') as f:
                while b:=f.read(8*1024*1024):h.update(b)
            if h.hexdigest()!=hashes[name]:raise ValueError(f'Existing final checksum mismatch: {name}')
            report(name,state='verified',bytes=size,sha256=h.hexdigest());return
        for attempt in range(8):
            try:
                offset=part.stat().st_size if part.exists() else 0
                if offset>size:raise ValueError(f'Oversize partial: {name}')
                h=hashlib.sha256()
                if offset:
                    with part.open('rb') as f:
                        while b:=f.read(8*1024*1024):h.update(b)
                if offset<size:
                    headers={'Range':f'bytes={offset}-'} if offset else {}
                    with urllib.request.urlopen(urllib.request.Request(row['cdn_link'],headers=headers),timeout=90) as response:
                        if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                            raise ValueError('Server did not honor resume range')
                        last=0
                        with part.open('ab') as out:
                            while b:=response.read(8*1024*1024):
                                if offset+len(b)>size:raise ValueError('Response exceeds declared archive size')
                                out.write(b);h.update(b);offset+=len(b)
                                if time.monotonic()-last>10:
                                    report(name,state='downloading',bytes=offset,attempt=attempt+1)
                                    with guard:
                                        scan_space = time.monotonic() >= next_space_scan[0]
                                        if scan_space: next_space_scan[0] = time.monotonic() + 30
                                    if scan_space and disk_bytes(root)>args.max_bytes-reserve:
                                        raise ValueError('Storage cap reached')
                                    last=time.monotonic()
                if offset!=size:raise IOError(f'Short download: {offset}/{size}')
                if h.hexdigest()!=hashes[name]:
                    part.unlink();raise IOError('SHA256 mismatch; discarded corrupt partial')
                part.replace(final)
                report(name,state='verified',bytes=size,sha256=h.hexdigest());return
            except Exception as e:
                # Never log signed URLs or full HTTP response bodies.
                report(name,state='retrying',error=type(e).__name__,attempt=attempt+1)
                if isinstance(e,ValueError) or attempt==7:raise
                time.sleep(min(60,2**attempt))
    report()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(download,r) for r in rows]
            for future in concurrent.futures.as_completed(futures):future.result()
        status['state']='complete';status['actual_disk_bytes']=disk_bytes(root)
        if status['actual_disk_bytes']>args.max_bytes:raise ValueError('Final storage cap exceeded')
        report()
    except BaseException as e:
        status['state']='failed';status['error']=type(e).__name__;report();raise

if __name__=='__main__':main()
