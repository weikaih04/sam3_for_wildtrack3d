"""Fixed seeded SA-V training clips for before/after fitting and visual checks.

Only the first manual box is supplied. Scored boxes use the same V2 evaluator
math; these resized training-clip metrics are not full validation results.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch

from training.dataset.box_vos_dataset import InitialBoxVOSDataset
from training.dataset.transforms import RandomResizeAPI, ToTensorAPI, NormalizeAPI
from training.dataset.vos_raw_dataset import MP4RawDataset
from training.dataset.vos_sampler import RandomUniformSampler
from training.model.box_tracking.geometry import masks_to_boxes
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.scripts.evaluate_box_tracking import frame_statistics, mask_statistics
from training.utils.data_utils import collate_fn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--official',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--videos',type=int,default=4)
    p.add_argument('--clips-per-video',type=int,default=4)
    p.add_argument('--seed',type=int,default=3100)
    a=p.parse_args()
    torch.set_num_threads(4)
    a.output.mkdir(parents=True,exist_ok=True)
    raw=MP4RawDataset(a.manifest,a.root)
    chosen={}
    for index,row in enumerate(raw.records):
        chosen.setdefault(row['video_id'],index)
    chosen=list(chosen.items())[:a.videos]
    dataset=InitialBoxVOSDataset([
        RandomResizeAPI(1008,square=True,consistent_transform=True),
        ToTensorAPI(),NormalizeAPI([.5]*3,[.5]*3)],False,raw,RandomUniformSampler(8,16),1)
    model=MaskToBoxBaseline(a.official,1008,joint_checkpoint=a.checkpoint,
                            output_kind='box_head',return_mask_logits=True)
    reports=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for video_no,(video_id,index) in enumerate(chosen):
            for clip_no in range(a.clips_per_video):
                seed=a.seed+1000*video_no+clip_no
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                sample=dataset[index]
                batch=collate_fn([sample],dict_key='all')
                frame_ids=[frame.objects[0].frame_index for frame in sample.frames]
                object_ids=[obj.object_id for obj in sample.frames[0].objects]
                initial,valid=masks_to_boxes(batch.masks[0].cuda())
                assert valid.all()
                state=model.new_state(len(initial),'cuda',batch.num_frames)
                rows=[]; mask_rows=[]; predictions=[]; renders=[]
                for t in range(batch.num_frames):
                    image=batch.flat_img_batch[t:t+1].cuda()
                    gtmask=batch.masks[t].cuda()
                    target,visible=masks_to_boxes(gtmask)
                    result=model.step(image,state,initial_boxes=initial if t==0 else None)
                    masks,mask_valid=masks_to_boxes(result['mask_logits'][:,0]>0)
                    score=result['object_score_logits'].sigmoid().squeeze(-1)
                    if t:
                        rows.append(frame_statistics(result['boxes'],score,target,visible,initial))
                        mask_rows.append(frame_statistics(masks,score,target,visible,initial))
                        rows[-1].update(mask_statistics(result['mask_logits'],gtmask))
                        predictions.append(dict(frame=frame_ids[t],boxes=result['boxes'].cpu().tolist(),
                                                mask_boxes=masks.cpu().tolist(),target=target.cpu().tolist(),
                                                visible=visible.cpu().tolist(),scores=score.cpu().tolist()))
                    if clip_no==0:
                        rgb=((image[0].cpu().float()+1)*127.5).clamp(0,255).byte().permute(1,2,0).numpy()
                        canvas=Image.fromarray(rgb).resize((672,672))
                        draw=ImageDraw.Draw(canvas)
                        draw.rectangle((0,0,672,36),fill='black')
                        draw.text((8,6),f'{video_id} frame {frame_ids[t]} | GT yellow; token-box red; mask-box cyan',fill='white')
                        if t==0: draw.text((8,20),'Initial box prompt; frame excluded from metrics',fill='white')
                        for kind,boxes,color,show in (
                            ('GT',target,'yellow',visible),('mask',masks,'cyan',mask_valid),
                            ('token',result['boxes'],'red',torch.ones_like(visible) if t else torch.zeros_like(visible))):
                            for obj_id,box,display in zip(object_ids,boxes.cpu(),show.cpu()):
                                if display:
                                    xy=(box.float()*672).tolist()
                                    draw.rectangle(xy,outline=color,width=2)
                                    draw.text((xy[0],max(38,xy[1]-12)),f'{kind} {obj_id}',fill=color)
                        renders.append(canvas)
                totals={k:sum(x[k] for x in rows) for k in rows[0]}
                mask_total={k:sum(x[k] for x in mask_rows) for k in mask_rows[0]}
                record=dict(video=video_id,clip=clip_no,seed=seed,object_ids=object_ids,frames=frame_ids,
                            totals=totals,mask_box_totals=mask_total,predictions=predictions)
                reports.append(record)
                (a.output/f'{video_id}_clip{clip_no}.json').write_text(json.dumps(record,indent=2)+'\n')
                if renders:
                    renders[1].save(a.output/f'{video_id}_frame1.png')
                    renders[0].save(a.output/f'{video_id}.gif',save_all=True,append_images=renders[1:],
                                    duration=167,loop=0)
                print(json.dumps(dict(video=video_id,clip=clip_no,
                                      box_iou=totals['iou_sum']/totals['visible'],
                                      mask_box_iou=mask_total['iou_sum']/mask_total['visible'])),flush=True)
    total={k:sum(x['totals'][k] for x in reports) for k in reports[0]['totals']}
    mask_total={k:sum(x['mask_box_totals'][k] for x in reports) for k in reports[0]['mask_box_totals']}
    summary=dict(protocol='Fixed seeded eight-frame TRAINING clips; resized manual masks; first box only; no corrections',
                 checkpoint=a.checkpoint,reference_policy=model.reference_policy,clip_ids=[
                     {k:x[k] for k in ('video','clip','seed','object_ids','frames')} for x in reports],
                 unique_videos=len(chosen),clips=len(reports),box_iou=total['iou_sum']/total['visible'],
                 mask_box_iou=mask_total['iou_sum']/mask_total['visible'],
                 mask_iou=total['mask_iou_sum']/total['mask_visible'],totals=total)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
