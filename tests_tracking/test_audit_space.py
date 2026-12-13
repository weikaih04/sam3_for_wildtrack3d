from pathlib import Path
import pytest
from training.scripts.audit_sav import count_unverified_bytes
from training.scripts.download_sav import disk_bytes


def test_space_audit_counts_unexpected_files_and_detects_missing(tmp_path):
    folder=tmp_path/'extracted'/'shard';folder.mkdir(parents=True)
    known=folder/'known';known.write_bytes(b'known')
    (folder/'extra').write_bytes(b'x'*5000)
    (tmp_path/'log').write_bytes(b'log')
    paths={str(known.relative_to(tmp_path))}
    info=known.stat();known_bytes=max(info.st_size,info.st_blocks*512)
    assert known_bytes+count_unverified_bytes(tmp_path,paths)==disk_bytes(tmp_path)
    known.unlink()
    with pytest.raises(ValueError):count_unverified_bytes(tmp_path,paths)
