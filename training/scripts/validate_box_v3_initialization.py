"""Audit a fresh V3 export against actual official detector/downsampler weights."""
import argparse
import json
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    student=torch.load(a.student,map_location='cpu',weights_only=True)
    official=torch.load(a.official,map_location='cpu',weights_only=True)
    official=official.get('model',official)
    assert student['format']=='sam31_multiplex_box_v3'
    assert not student['trained'], 'Use the fresh initialization export for this audit'
    checked={}
    for target,source in [('decoder.box_head.','detector.transformer.decoder.bbox_embed.'),
                          ('decoder.box_norm.','detector.transformer.decoder.norm.'),
                          ('memory_encoder.box_downsampler.','tracker.model.maskmem_backbone.mask_downsampler.'),
                          ('memory_encoder.pix_feat_proj.','tracker.model.maskmem_backbone.pix_feat_proj.'),
                          ('memory_encoder.fuser.','tracker.model.maskmem_backbone.fuser.')]:
        count=0
        for key,value in student['model'].items():
            if key.startswith(target):
                source_key=source+key[len(target):]
                if source_key not in official:raise ValueError(f'Missing source weight {source_key}')
                if not torch.equal(value,official[source_key]):raise ValueError(f'Weight mismatch {key}')
                count+=1
        if not count:raise ValueError(f'Empty module {target}')
        checked[target]=count
    assert not any('geometry_proj' in k or 'hypernetwork' in k or 'output_upscaling' in k for k in student['model'])
    result=dict(state='passed',format=student['format'],architecture=student['architecture'],
                exact_weight_tensors=checked,student=str(a.student.resolve()),
                official=str(a.official.resolve()),scope='Fresh initialization; exact detector head/norm and downsampler/fuser/image-projection copies')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
