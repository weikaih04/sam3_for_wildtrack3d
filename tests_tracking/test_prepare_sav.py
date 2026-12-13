import json
import cv2
import numpy as np
from training.scripts.prepare_sav import prepare_video
from training.dataset.vos_raw_dataset import JSONRawDataset


def test_stream_extraction_keeps_original_ids_and_resumes(tmp_path):
    video = tmp_path / 'sav_test.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 24, (16,16))
    assert writer.isOpened()
    for i in range(8): writer.write(np.full((16,16,3), i*20, dtype=np.uint8))
    writer.release()
    video.with_name('sav_test_manual.json').write_text(json.dumps({'masklet': [[{}], [{}]]}))
    output = tmp_path / 'prepared'
    result = prepare_video(video, output)
    assert result['frames'] == 2
    assert sorted(p.name for p in (output/'frames'/'sav_test').glob('*.jpg')) == ['00000.jpg','00004.jpg']
    assert prepare_video(video, output) == result
    ds = JSONRawDataset(str(output/'frames'),str(output/'annotations'),ann_every=4)
    frames, _ = ds.get_video(0)
    assert [f.frame_idx for f in frames.frames] == [0,4]
