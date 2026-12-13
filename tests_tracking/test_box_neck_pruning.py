import torch
from torch import nn
from sam3.model.data_misc import NestedTensor
from sam3.model.necks import Sam3TriViTDetNeck
from sam3.model.vl_combiner import TriHeadVisionOnly


class TinyTrunk(nn.Module):
    channel_list=[16]
    def forward(self,x):return [x.tensors]


class ZeroPosition(nn.Module):
    def forward(self,x):return torch.zeros_like(x)


def test_official_neck_flags_skip_detector_and_preserve_tracking_features():
    neck=Sam3TriViTDetNeck(TinyTrunk(),ZeroPosition(),8)
    backbone=TriHeadVisionOnly(neck,8).eval()
    calls=[]
    hooks=[c.register_forward_hook(lambda *a:calls.append(1)) for c in neck.convs]
    x=NestedTensor(torch.randn(2,16,4,4),None)
    with torch.no_grad():
        full=backbone.forward_image(x,need_sam3_out=True)
        assert len(calls)==3
        calls.clear()
        tracker=backbone.forward_image(x,need_sam3_out=False)
    assert calls==[]
    assert 'backbone_fpn' not in tracker
    for branch in ('interactive','sam2_backbone_out'):
        for a,b in zip(full[branch]['backbone_fpn'],tracker[branch]['backbone_fpn']):
            torch.testing.assert_close(a.tensors,b.tensors,rtol=0,atol=0)
    for hook in hooks:hook.remove()
