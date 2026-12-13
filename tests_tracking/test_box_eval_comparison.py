import json
import pytest
from training.scripts.compare_box_evaluations import compare


def write_eval(root,iou,frame='00004',**metadata):
    root.mkdir()
    (root/'summary.json').write_text(json.dumps(dict(protocol='test',videos=1,max_frames=2,mean_visible_iou=iou,static_visible_iou=.25,**metadata)))
    (root/'sav_test.json').write_text(json.dumps(dict(initialized_objects=1,annotated_objects=1,scored_frames=1,predictions=[dict(frame=frame)],totals=dict(visible=1,absent=0,iou_sum=iou,static_iou_sum=.25))))


def test_paired_gain_and_static_baseline(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';write_eval(a,.1);write_eval(b,.6)
    r=compare(a,b,100)
    assert r['paired_iou_gain']==pytest.approx(.5)
    assert r['gain_over_static']==pytest.approx(.35)
    assert r['paired_gain_ci95']==pytest.approx([.5,.5])


def test_different_frame_cohorts_rejected(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';write_eval(a,.1);write_eval(b,.6,frame='00008')
    with pytest.raises(ValueError,match='Frame mismatch'):compare(a,b,100)


def test_different_declared_resolutions_rejected(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    write_eval(a,.1,image_size=672);write_eval(b,.6,image_size=1008)
    with pytest.raises(ValueError,match='image_size 672 != 1008'):
        compare(a,b,100)


def test_same_resolution_allows_intentional_prompt_comparison(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    write_eval(a,.1,image_size=1008,initialization_prompt='mask')
    write_eval(b,.6,image_size=1008,initialization_prompt='box')
    result=compare(a,b,100)
    assert result['paired_iou_gain']==pytest.approx(.5)
    assert result['resolution_verification']==dict(status='verified_equal',reference=1008,candidate=1008)


@pytest.mark.parametrize('sizes', [(None,None),(672,None),(None,1008)])
def test_legacy_resolution_metadata_is_explicitly_unverified(tmp_path,sizes):
    a,b=tmp_path/'a',tmp_path/'b'
    for root,iou,size in zip((a,b),(.1,.6),sizes):
        write_eval(root,iou,**({} if size is None else dict(image_size=size)))
    result=compare(a,b,100)
    assert result['paired_iou_gain']==pytest.approx(.5)
    assert result['resolution_verification']==dict(status='missing_metadata',reference=sizes[0],candidate=sizes[1])
