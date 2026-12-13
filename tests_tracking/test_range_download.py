import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading


def test_parallel_ranges_resume_and_verify_last_archive(tmp_path):
    payload=b'range-test-data'*150000
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start,end=map(int,self.headers['Range'].split('=')[1].split('-'))
            self.send_response(206)
            self.send_header('Content-Range',f'bytes {start}-{end}/{len(payload)}')
            self.send_header('Content-Length',str(end-start+1));self.end_headers()
            self.wfile.write(payload[start:end+1])
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        names=[f'sav_{i:03d}.tar' for i in range(56)]+['sav_val.tar','sav_test.tar']
        rows=[dict(file_name=n,bytes=len(payload),cdn_link=f'http://127.0.0.1:{server.server_port}/{n}') for n in names]
        sha=hashlib.sha256(payload).hexdigest()
        (tmp_path/'manifest.json').write_text(json.dumps(rows))
        (tmp_path/'sav_sha256sum.chk').write_text(''.join(f'{sha}  {n}\n' for n in names))
        state=dict(state='failed',files={n:dict(state='verified',sha256=sha) for n in names[:-1]})
        (tmp_path/'status.json').write_text(json.dumps(state))
        (tmp_path/'archives').mkdir();(tmp_path/'archives/sav_test.tar.part').write_bytes(payload[:123])
        subprocess.run([sys.executable,'-m','training.scripts.finish_sav_ranges','--root',str(tmp_path),
            '--file','sav_test.tar','--chunk-mib','1','--workers','2'],check=True,capture_output=True)
        assert (tmp_path/'archives/sav_test.tar').read_bytes()==payload
        result=json.loads((tmp_path/'status.json').read_text())
        assert result['state']=='complete' and result['files']['sav_test.tar']['sha256']==sha
    finally:
        server.shutdown();server.server_close();thread.join()
