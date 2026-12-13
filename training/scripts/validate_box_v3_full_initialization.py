"""Compare every learned V3 initialization tensor with the raw official checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from training.model.box_tracking.checkpoint import load_student


def source_key(name, official):
    if name.startswith('backbone.'):
        tracker = 'tracker.model.' + name
        return tracker if tracker in official else 'detector.' + name
    prefixes = (
        ('memory_attention.', 'tracker.model.transformer.encoder.'),
        ('decoder.box_head.', 'detector.transformer.decoder.bbox_embed.'),
        ('decoder.box_norm.', 'detector.transformer.decoder.norm.'),
        ('decoder.object_tokens.', 'tracker.model.sam_mask_decoder.mask_tokens.'),
        ('decoder.presence_head.', 'tracker.model.sam_mask_decoder.pred_obj_score_head.'),
        ('decoder.quality_head.', 'tracker.model.sam_mask_decoder.iou_prediction_head.'),
        ('decoder.transformer.', 'tracker.model.sam_mask_decoder.transformer.'),
        ('decoder.obj_score_token.', 'tracker.model.sam_mask_decoder.obj_score_token.'),
        ('decoder.iou_token.', 'tracker.model.sam_mask_decoder.iou_token.'),
        ('memory_encoder.box_downsampler.', 'tracker.model.maskmem_backbone.mask_downsampler.'),
        ('memory_encoder.pix_feat_proj.', 'tracker.model.maskmem_backbone.pix_feat_proj.'),
        ('memory_encoder.fuser.', 'tracker.model.maskmem_backbone.fuser.'),
        ('memory_encoder.out_proj.', 'tracker.model.maskmem_backbone.out_proj.'),
        ('memory_encoder.position_encoding.', 'tracker.model.maskmem_backbone.position_encoding.'),
    )
    for target, source in prefixes:
        if name.startswith(target):
            return source + name[len(target):]
    if name.split('.')[0] in {'obj_ptr_proj', 'obj_ptr_tpos_proj', 'no_obj_ptr_linear',
                             'image_pe_layer', 'maskmem_tpos_enc', 'no_obj_embed_spatial',
                             'output_valid_embed', 'output_invalid_embed'}:
        return 'tracker.model.' + name
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student', type=Path, required=True)
    parser.add_argument('--official', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export = torch.load(args.student, map_location='cpu', weights_only=True)
    if export.get('format') != 'sam31_multiplex_box_v3' or export.get('trained') is not False:
        raise ValueError('Audit requires a V3 export explicitly marked trained=False')
    model = load_student(args.student, device='cpu')
    raw = torch.load(args.official, map_location='cpu', weights_only=True)
    official = raw.get('model', raw)
    parameters, buffers, errors = [], [], []
    for name, value in model.named_parameters(remove_duplicate=False):
        source = source_key(name, official)
        original = official.get(source)
        status = ('unmapped' if source is None else 'missing_source' if original is None
                  else 'exact' if torch.equal(value.detach(), original) else 'unequal')
        row = dict(name=name, source=source, shape=list(value.shape), numel=value.numel(),
                   trainable=value.requires_grad, status=status)
        parameters.append(row)
        if status != 'exact':
            errors.append(row)
    # These are explicitly saved scalar configuration values, not checkpoint weights.
    config_buffers = {'object_score_logit_threshold', 'memory_encoder.probability_scale',
                      'memory_encoder.probability_bias', 'memory_encoder.condition_fg',
                      'memory_encoder.condition_bg'}
    for name, value in model.named_buffers(remove_duplicate=False):
        source = source_key(name, official)
        original = official.get(source)
        if original is not None and torch.equal(value, original):
            status = 'exact'
        elif original is not None and name.endswith('freqs_cis') and value.shape != original.shape:
            status = 'regenerated_resolution_shape'
        elif name in config_buffers:
            status = 'configuration_scalar'
        else:
            status = 'missing_source' if original is None else 'unequal'
        row = dict(name=name, source=source, shape=list(value.shape),
                   official_shape=list(original.shape) if original is not None else None,
                   persistent=name in export['model'], status=status)
        if status == 'configuration_scalar':
            row['value'] = value.item()
        buffers.append(row)
        if status in ('missing_source', 'unequal'):
            errors.append(row)
    classified = {r['name'] for r in parameters + buffers}
    unclassified = sorted(set(export['model']) - classified)
    if unclassified:
        errors.append(dict(unclassified_export_tensors=unclassified))
    result = dict(state='failed' if errors else 'passed',
                  student=str(args.student.resolve()), official=str(args.official.resolve()),
                  trained=export['trained'], architecture=export['architecture'],
                  learned_tensor_count=len(parameters), learned_parameter_count=sum(r['numel'] for r in parameters),
                  trainable_parameter_count=sum(r['numel'] for r in parameters if r['trainable']),
                  learned_status_counts=dict(Counter(r['status'] for r in parameters)),
                  buffer_status_counts=dict(Counter(r['status'] for r in buffers)),
                  parameters=parameters, buffers=buffers, errors=errors,
                  scope='Every learned exported tensor compared directly with raw official weights; buffers classified separately. Weight equality does not imply runtime or accuracy equivalence across resolutions.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('parameters', 'buffers')}, indent=2), flush=True)
    if errors:
        raise RuntimeError(f'Full initialization audit found {len(errors)} discrepancies; see {args.output}')


if __name__ == '__main__':
    main()
