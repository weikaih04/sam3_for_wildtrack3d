import json
from pathlib import Path
import pytest
from training.scripts.gate_mask_projection_results import compare


def write_eval(folder, mask=.7, box=.6, fp=1, frame='00004'):
    folder.mkdir(exist_ok=True)
    totals = dict(visible=10, absent=2, mask_visible=10, fp=fp,
                  mask_absent_nonempty=fp, iou_sum=box*10, mask_iou_sum=mask*10)
    summary = dict(model_kind='joint_mask_memory_mask', videos=1, totals=totals,
                   mean_visible_mask_iou=mask, mean_visible_iou=box,
                   protocol='test', image_size=1008, max_frames=0, initial_prompt='box',
                   mask_checkpoint='official.pt', mask_metric_protocol='Jaccard',
                   clip_boxes=False, joint_checkpoint=str(folder/'checkpoint.pt'))
    (folder/'summary.json').write_text(json.dumps(summary))
    (folder/'sav_test.json').write_text(json.dumps(dict(video='sav_test', totals=totals,
        object_ids=['000'], predictions=[dict(frame=frame)])))


@pytest.mark.parametrize('mask,box,fp,accepted', [(.7,.6,1,True),(.71,.61,0,True),(.69,.7,1,False),(.8,.59,1,False),(.8,.7,2,False)])
def test_both_metrics_and_absence_are_required(tmp_path, mask, box, fp, accepted):
    write_eval(tmp_path/'base')
    write_eval(tmp_path/'candidate', mask, box, fp)
    assert compare(tmp_path/'base', tmp_path/'candidate')['accepted'] is accepted


def test_mismatched_frame_coverage_rejected(tmp_path):
    write_eval(tmp_path/'base')
    write_eval(tmp_path/'candidate', frame='00008')
    with pytest.raises(ValueError, match='coverage'):
        compare(tmp_path/'base', tmp_path/'candidate')


def test_fabricated_summary_rejected(tmp_path):
    write_eval(tmp_path/'base')
    write_eval(tmp_path/'candidate')
    path=tmp_path/'candidate'/'summary.json'
    value=json.loads(path.read_text()); value['mean_visible_iou']=.9
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='metric'):
        compare(tmp_path/'base', tmp_path/'candidate')
