import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from pycocotools import mask as masks
from training.dataset.vos_raw_dataset import JSONRawDataset
from training.dataset.vos_segment_loader import JSONSegmentLoader
from training.utils.merge_checkpoint import merge_tracker_into_full_ckpt


def test_sav_frame_alignment_and_overlapping_masks(tmp_path):
    frames = tmp_path / 'frames' / 'sav_000001'
    frames.mkdir(parents=True)
    ann = tmp_path / 'ann'
    ann.mkdir()
    a = np.ones((4, 4), dtype=np.uint8, order='F')
    b = a.copy(order='F'); b[:2] = 0
    def rle(x):
        d = masks.encode(x); d['counts'] = d['counts'].decode(); return d
    rows = [[rle(a), rle(b)], [rle(b), rle(a)]]
    path = ann / 'sav_000001_manual.json'
    path.write_text(json.dumps({'masklet': rows}))
    for i in [0, 1, 4]:
        Image.new('RGB', (4, 4)).save(frames / f'{i:05d}.jpg')
    ds = JSONRawDataset(str(frames.parent), str(ann), ann_every=4)
    video, loader = ds.get_video(0)
    assert [f.frame_idx for f in video.frames] == [0, 4]
    assert torch.equal(loader.load(4)[0], torch.from_numpy(b))
    assert (loader.load(0)[0] & loader.load(0)[1]).sum() == 8
    with pytest.raises(AssertionError): loader.load(1)


def test_empty_annotation_selection(tmp_path):
    p = tmp_path / 'a.json'; p.write_text(json.dumps({'masklet': [[None, None]]}))
    assert JSONSegmentLoader(p).load(0) == {0: None, 1: None}


def test_checkpoint_merge_preserves_detector_and_raw_structure(tmp_path):
    pre = {'detector.backbone.x': torch.ones(2), 'detector.head': torch.ones(1),
           'tracker.model.head': torch.zeros(2)}
    torch.save(pre, tmp_path / 'pre.pt')
    torch.save({'model': {'head': torch.ones(2)}}, tmp_path / 'ft.pt')
    merge_tracker_into_full_ckpt(str(tmp_path/'pre.pt'), str(tmp_path/'ft.pt'), str(tmp_path/'out.pt'))
    out = torch.load(tmp_path/'out.pt', weights_only=True)
    assert set(out) == {'model'}
    assert torch.equal(out['model']['detector.head'], pre['detector.head'])
    assert out['model']['tracker.model.head'].sum() == 2


@pytest.mark.parametrize('weights', [{'unknown': torch.ones(1)}, {'head': torch.ones(3)}])
def test_checkpoint_rejects_incompatible_weights(tmp_path, weights):
    torch.save({'tracker.model.head': torch.ones(2)}, tmp_path/'pre.pt')
    torch.save({'model': weights}, tmp_path/'ft.pt')
    with pytest.raises(ValueError):
        merge_tracker_into_full_ckpt(str(tmp_path/'pre.pt'), str(tmp_path/'ft.pt'), str(tmp_path/'out.pt'))
    assert not (tmp_path/'out.pt').exists()
