import torch
from training.scripts.evaluate_box_tracking import box_iou,frame_statistics


def test_exact_and_disjoint_iou():
    a=torch.tensor([[0.,0.,.5,.5],[0.,0.,.1,.1]])
    b=torch.tensor([[0.,0.,.5,.5],[.8,.8,.9,.9]])
    torch.testing.assert_close(box_iou(a,b),torch.tensor([1.,0.]))


def test_absence_excluded_from_regression_and_presence_gates_success():
    boxes=torch.tensor([[.1,.1,.4,.4],[.2,.2,.5,.5],[.3,.3,.6,.6]])
    r=frame_statistics(boxes,torch.tensor([.9,.1,.9]),boxes,torch.tensor([True,True,False]),boxes)
    assert r==dict(visible=2,absent=1,iou_sum=2.,gated_iou_sum=1.,static_iou_sum=2.,success50=2,gated_success50=1,tp=1,fp=1,fn=1)


def test_mask_metric_counts_misses_and_absent_foreground():
    from training.scripts.evaluate_box_tracking import mask_statistics
    gt=torch.zeros(3,4,4,dtype=torch.bool)
    gt[:2,:2,:2]=True
    logits=torch.full((3,1,4,4),-1.)
    logits[0,0,:2,:2]=1.
    logits[2]=1.
    result=mask_statistics(logits,gt)
    assert result==dict(mask_iou_sum=1.,mask_visible=2,mask_absent_nonempty=1)


def test_mask_metric_upsamples_logits_to_native_gt_size():
    from training.scripts.evaluate_box_tracking import mask_statistics
    logits=torch.tensor([[[[1.,-1.],[1.,-1.]]]])
    gt=torch.zeros(1,4,8,dtype=torch.bool);gt[:,:,:4]=True
    assert mask_statistics(logits,gt)['mask_iou_sum']==1.


def test_mask_metric_rejects_silent_object_truncation():
    import pytest
    from training.scripts.evaluate_box_tracking import mask_statistics
    with pytest.raises(ValueError,match='align by object'):
        mask_statistics(torch.ones(2,1,4,4),torch.ones(1,4,4))


def test_tiny_box_self_iou():
    a=torch.tensor([[0.,0.,1/4096,1/4096]])
    assert box_iou(a,a).item()==1
