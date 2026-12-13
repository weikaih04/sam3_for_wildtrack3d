import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import pytest
from training.scripts.download_sav import select_files

SCRIPT = Path(__file__).resolve().parents[1]/'training/scripts/download_sav.py'
NAMES = [f'sav_{i:03d}.tar' for i in range(56)]+['sav_val.tar','sav_test.tar']


def test_manifest_requires_complete_standard_dataset():
    rows = [dict(file_name=n,bytes=4) for n in NAMES]
    assert len(select_files(rows+[dict(file_name='videos_fps_24.tar',bytes=999)])) == 58
    with pytest.raises(ValueError):select_files(rows[:-1])
    with pytest.raises(ValueError):select_files(rows+[rows[0]])


def test_download_resume_checksums_and_storage_cap(tmp_path):
    payload=b'tiny test archive contents'
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            offset=int(self.headers.get('Range','bytes=0-').split('=')[1].split('-')[0])
            self.send_response(206 if offset else 200)
            self.send_header('Content-Length',str(len(payload)-offset))
            if offset:self.send_header('Content-Range',f'bytes {offset}-{len(payload)-1}/{len(payload)}')
            self.end_headers();self.wfile.write(payload[offset:])
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        rows=[dict(file_name=n,bytes=len(payload),cdn_link=f'http://127.0.0.1:{server.server_port}/{n}') for n in NAMES]
        (tmp_path/'manifest.json').write_text(json.dumps(rows))
        sha=hashlib.sha256(payload).hexdigest()
        (tmp_path/'sav_sha256sum.chk').write_text(''.join(f'{sha}  {n}\n' for n in NAMES))
        cmd=[sys.executable,str(SCRIPT),'--root',str(tmp_path),'--workers','2']
        failure=subprocess.run(cmd+['--max-bytes','1000'],capture_output=True)
        assert failure.returncode != 0
        assert not list((tmp_path/'archives').glob('*.tar'))
        (tmp_path/'archives'/f'{NAMES[0]}.part').write_bytes(payload[:5])
        subprocess.run(cmd,check=True,capture_output=True)
        status=json.loads((tmp_path/'status.json').read_text())
        assert status['state']=='complete'
        assert len(status['files'])==58
        assert all(v['sha256']==sha and v['state']=='verified' for v in status['files'].values())
        assert all((tmp_path/'archives'/n).read_bytes()==payload for n in NAMES)
        assert not list((tmp_path/'archives').glob('*.part'))
        # An extracted, checksummed shard must not be downloaded again on resume.
        extracted=tmp_path/'extracted'/'sav_000';extracted.mkdir(parents=True)
        member=extracted/'sample.mp4';member.write_bytes(payload)
        receipts=tmp_path/'receipts';receipts.mkdir()
        (receipts/(NAMES[0]+'.json')).write_text(json.dumps(dict(archive_sha256=sha,
            archive_bytes=len(payload),files=[dict(path=str(member.relative_to(tmp_path)),bytes=len(payload),sha256=sha)])))
        (tmp_path/'archives'/NAMES[0]).unlink()
        subprocess.run(cmd,check=True,capture_output=True)
        status=json.loads((tmp_path/'status.json').read_text())
        assert status['files'][NAMES[0]]['storage']=='extracted'
        assert not (tmp_path/'archives'/NAMES[0]).exists()
    finally:
        server.shutdown();server.server_close();thread.join()
