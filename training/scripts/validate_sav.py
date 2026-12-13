"""Validate real SA-V samples through MP4 loading, augmentation and collation."""
import argparse
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from hydra import initialize_config_module, compose
from hydra.utils import instantiate
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_dataset import VOSDataset
from training.dataset.vos_sampler import RandomUniformSampler
from training.utils.data_utils import collate_fn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=100)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    prep=json.loads((root/'preparation.json').read_text())
    if not args.allow_partial and prep['state']!='complete':
        raise ValueError('Full preparation has not completed')
    os.environ['SAV_ROOT']=str(root)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.set_num_threads(2)
    with initialize_config_module(config_module='training.configs',version_base=None):
        cfg=compose(config_name='sam3_multiplex/sam31_sav_mp4')
    raw=MP4RawDataset(root/'train.jsonl',root)
    transforms=instantiate(cfg.vos.train_transforms)
    dataset=VOSDataset(transforms,False,raw,RandomUniformSampler(8,4),1)
    ids=np.linspace(0,len(dataset)-1,min(args.samples,len(dataset)),dtype=int).tolist()
    tested=[];start=time.time()
    for offset in range(0,len(ids),2):
        group=ids[offset:offset+2]
        batch=collate_fn([dataset[i] for i in group],dict_key='all')
        if batch.img_batch.shape[:2] != (8,len(group)) or batch.img_batch.shape[-2:] != (672,672):
            raise ValueError('Unexpected image batch shape')
        if batch.masks.shape[0]!=8 or batch.masks.shape[-2:]!=(672,672):
            raise ValueError('Unexpected mask shape')
        if not torch.isfinite(batch.img_batch).all() or not batch.masks.any():
            raise ValueError('Invalid sampled batch')
        tested.extend(raw.records[i]['video_id'] for i in group)
    result=dict(state='passed',preparation_complete=prep['state']=='complete',
                videos_available=len(dataset),tested_videos=tested,seconds=time.time()-start,
                frame_count=8,resolution=672,seed=2026)
    output=root/('validation_partial.json' if args.allow_partial else 'validation.json')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(result,tested_videos=len(tested)),indent=2))

if __name__=='__main__':main()
