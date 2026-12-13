"""Inference-only reference ablations with identical native mask tokens.

Run on allocated GPUs. One native recurrence supplies every counterfactual
readout: no GT corrections, no retraining, and no production policy changes.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from sam3.model.box_ops import box_xyxy_to_cxcywh
from training.model.box_tracking.aligned_modules import predict_reference_boxes, next_reference_boxes
from training.model.box_tracking.geometry import masks_to_boxes
from training.model.box_tracking.mask_baseline import MaskToBoxBaseline
from training.scripts.evaluate_box_tracking import frame_statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--official', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--videos', type=int, default=32, help='0 selects the entire validation set')
    p.add_argument('--max-frames', type=int, default=0)
    a = p.parse_args()
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    torch.set_num_threads(4)
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    a.output.mkdir(parents=True, exist_ok=True)
    model = MaskToBoxBaseline(a.official, image_size=1008, joint_checkpoint=a.checkpoint,
                              output_kind='box_head', return_mask_logits=True)
    gtroot = a.root/'Annotations_6fps'
    names = sorted(x.name for x in gtroot.iterdir() if x.is_dir())
    if a.videos:
        names = names[:a.videos]
    reports = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for name in names[rank::world]:
            objdirs = sorted(x for x in (gtroot/name).iterdir() if x.is_dir())
            frames = sorted({x.name for d in objdirs for x in d.glob('*.png')})
            if a.max_frames:
                frames = frames[:a.max_frames]
            state = None
            stats = {x: [] for x in ('self', 'initial', 'previous_mask', 'current_mask', 'mask_to_box')}
            bins = {x: {} for x in stats}
            references = {}
            max_self_error = 0.
            for filename in frames:
                with Image.open(a.root/'JPEGImages_24fps'/name/(Path(filename).stem+'.jpg')) as im:
                    width, height = im.size
                    image = np.array(im.convert('RGB').resize((1008,1008),Image.Resampling.BILINEAR),copy=True)
                masks = []
                for d in objdirs:
                    if (d/filename).exists():
                        with Image.open(d/filename) as im:
                            mask = np.array(im)>0
                    else:
                        mask = np.zeros((height,width),dtype=bool)
                    masks.append(torch.from_numpy(mask))
                target, valid = masks_to_boxes(torch.stack(masks))
                if state is None:
                    ids = valid.nonzero().flatten()
                    if not len(ids):
                        continue
                    initial = target[ids].cuda()
                    initial_ref = box_xyxy_to_cxcywh(initial).detach()
                    references = {x: initial_ref.clone() for x in ('self','previous_mask')}
                    state = model.new_state(len(ids),'cuda',len(frames))
                image = torch.from_numpy(image).permute(2,0,1).cuda().float()[None]/127.5-1
                result = model.step(image,state,initial_boxes=initial if state.frame_idx==0 else None)
                t = state.frame_idx-1
                out = state.outputs['cond_frame_outputs' if t==0 else 'non_cond_frame_outputs'][t]
                if t == 0:
                    # Use the exact prompt round trip (normalized -> pixels ->
                    # normalized) that the production tracker decoded.
                    initial_ref = out['box_reference'].clone()
                    references = {x:initial_ref.clone() for x in ('self','previous_mask')}
                token = out['sam_output_token']
                mask_boxes, mask_valid = masks_to_boxes(out['pred_masks_high_res'][:,0]>0)
                mask_ref = box_xyxy_to_cxcywh(mask_boxes)
                preds = {'mask_to_box':mask_boxes}
                for policy, reference in (('self',references['self']), ('initial',initial_ref),
                                           ('previous_mask',references['previous_mask']),('current_mask',mask_ref)):
                    preds[policy] = predict_reference_boxes(model.teacher.box_head,model.teacher.box_norm,
                                                            token,reference).clamp(0,1)
                error = float((preds['self']-result['boxes']).abs().max())
                max_self_error = max(max_self_error,error)
                torch.testing.assert_close(preds['self'],result['boxes'],rtol=0,atol=1e-6)
                presence = out['object_score_logits'].squeeze(-1)>model.teacher.object_score_logit_threshold
                if t > 0:
                    references['self'] = next_reference_boxes(preds['self'],references['self'],presence,clip_boxes=True)
                    references['previous_mask'] = next_reference_boxes(mask_boxes,references['previous_mask'],
                                                                        presence & mask_valid,clip_boxes=True)
                    age_bin = '1-7' if t<8 else '8-23' if t<24 else '24-63' if t<64 else '64+'
                    for policy,prediction in preds.items():
                        row = frame_statistics(prediction,result['object_score_logits'].sigmoid().squeeze(-1),
                                               target[ids].cuda(),valid[ids].cuda(),initial)
                        stats[policy].append(row)
                        bins[policy].setdefault(age_bin,[]).append(row)
                # Native memory initialization uses the provided prompt as its
                # first reference. Counterfactuals follow that same convention.
            record = dict(video=name,object_ids=[objdirs[i].name for i in ids.tolist()] if state else [],
                          scored_frames=len(stats['self']),max_self_error=max_self_error,
                          policies={x: {k:sum(r[k] for r in rows) for k in rows[0]} if rows else {}
                                    for x,rows in stats.items()},
                          age_bins={x: {b:{k:sum(r[k] for r in rows) for k in rows[0]} for b,rows in age.items()}
                                    for x,age in bins.items()})
            reports.append(record)
            (a.output/f'{name}.json').write_text(json.dumps(record,indent=2)+'\n')
            print(json.dumps(dict(video=name,policies={x:r.get('iou_sum',0)/max(r.get('visible',0),1)
                                                      for x,r in record['policies'].items()})),flush=True)
    (a.output/f'rank{rank}.json').write_text(json.dumps(reports)+'\n')
    if world > 1:
        torch.distributed.init_process_group('gloo')
        torch.distributed.barrier()
    if rank == 0:
        allrows = sum([json.loads((a.output/f'rank{r}.json').read_text()) for r in range(world)],[])
        assert sorted(x['video'] for x in allrows)==names
        summary = dict(checkpoint=a.checkpoint,videos=len(names),max_frames=a.max_frames,
                       production_policy_changed=False,ground_truth_used_as_reference=False,
                       same_native_recurrence=True,max_self_error=max(x['max_self_error'] for x in allrows),policies={})
        for policy in stats:
            rows = [x['policies'][policy] for x in allrows if x['policies'][policy]]
            total = {k:sum(x[k] for x in rows) for k in rows[0]}
            summary['policies'][policy] = dict(mean_visible_iou=total['iou_sum']/total['visible'],totals=total,age_bins={})
            for age in ('1-7','8-23','24-63','64+'):
                grouped = [x['age_bins'][policy][age] for x in allrows if age in x['age_bins'][policy]]
                if grouped:
                    n=sum(x['visible'] for x in grouped)
                    summary['policies'][policy]['age_bins'][age]=dict(visible=n,mean_visible_iou=sum(x['iou_sum'] for x in grouped)/max(n,1))
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
