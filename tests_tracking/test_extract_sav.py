import hashlib
import io
import json
import tarfile
from pathlib import Path
import pytest
from training.scripts.extract_sav import extract_one,index_train


def make_tar(root,name,members):
    (root/'archives').mkdir(exist_ok=True)
    path=root/'archives'/name
    with tarfile.open(path,'w') as tar:
        for filename,data in members.items():
            info=tarfile.TarInfo(filename);info.size=len(data);tar.addfile(info,io.BytesIO(data))
    return dict(file_name=name,bytes=path.stat().st_size),hashlib.sha256(path.read_bytes()).hexdigest()


def test_extract_receipt_and_training_index(tmp_path):
    row,sha=make_tar(tmp_path,'sav_000.tar',{'sav_train/sav_000/sav_000001.mp4':b'video',
        'sav_train/sav_000/sav_000001_manual.json':json.dumps({'masklet_num':1,'masklet':[[{}]]*8}).encode()})
    with pytest.raises(ValueError):extract_one(tmp_path,row,sha,1000)
    result=extract_one(tmp_path,row,sha,10**12)
    assert not (tmp_path/'archives'/'sav_000.tar').exists()
    assert len(result['files'])==2
    assert extract_one(tmp_path,row,sha,10**12)==result
    stats=index_train(tmp_path,[result])
    assert stats['training_ready_videos']==1 and stats['manual_masklets']==1
    assert index_train(tmp_path,[result])==stats
    record=json.loads((tmp_path/'train.jsonl').read_text())
    assert (tmp_path/record['video']).read_bytes()==b'video'


def test_unsafe_tar_rejected_and_source_preserved(tmp_path):
    row,sha=make_tar(tmp_path,'sav_000.tar',{'../../outside':b'x'})
    with pytest.raises(ValueError):extract_one(tmp_path,row,sha,10**12)
    assert (tmp_path/'archives'/'sav_000.tar').exists()
    assert not (tmp_path/'receipts'/'sav_000.tar.json').exists()


def test_two_shards_extract_concurrently(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    pairs=[make_tar(tmp_path,f'sav_{i:03d}.tar',{f'sav_train/sav_{i:03d}/sample.mp4':b'x'*10000}) for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(extract_one,tmp_path,row,sha,10**12) for row,sha in pairs]
        results=[future.result() for future in futures]
    assert len(list((tmp_path/'receipts').glob('*.json')))==2
    assert not list((tmp_path/'archives').glob('*.tar'))
    for result in results:
        assert (tmp_path/result['files'][0]['path']).read_bytes()==b'x'*10000
