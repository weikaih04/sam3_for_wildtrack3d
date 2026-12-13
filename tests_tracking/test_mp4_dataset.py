import json
import cv2
import numpy as np
import torch
from pycocotools import mask as masks
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_dataset import load_images, VOSDataset
from training.dataset.vos_sampler import RandomUniformSampler


def test_mp4_loader_matches_frame_ids_and_retains_overlaps(tmp_path):
    video=tmp_path/'sav_000001.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),24,(32,32))
    assert writer.isOpened()
    for i in range(36):writer.write(np.full((32,32,3),i*6,dtype=np.uint8))
    writer.release()
    a=np.ones((32,32),dtype=np.uint8,order='F');b=a.copy(order='F');b[:16]=0
    def encode(x):
        r=masks.encode(x);r['counts']=r['counts'].decode();return r
    ann=tmp_path/'sav_000001_manual.json';ann.write_text(json.dumps({'masklet':[[encode(a),encode(b)]]*9}))
    record=dict(video_id='sav_000001',video=video.name,manual=ann.name,split='train')
    manifest=tmp_path/'train.jsonl';manifest.write_text(json.dumps(record)+'\n')
    raw=MP4RawDataset(manifest,tmp_path);clip,loader=raw.get_video(0)
    assert [f.frame_idx for f in clip.frames]==list(range(0,36,4))
    order=[clip.frames[3],clip.frames[1],clip.frames[3]]
    images=load_images(order)
    assert abs(np.asarray(images[0]).mean()-72)<6
    assert abs(np.asarray(images[1]).mean()-24)<6
    assert np.array_equal(images[0],images[2])
    dataset=VOSDataset([],False,raw,RandomUniformSampler(8,2),1)
    item=dataset[0]
    assert len(item.frames)==8 and len(item.frames[0].objects)==2
    assert item.frames[0].objects[0].segment.shape == (32,32)
    left,right=item.frames[0].objects
    assert (left.segment & right.segment).sum()==512
