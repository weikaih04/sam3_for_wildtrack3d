"""The two-video training path must preserve physical image/mask identities."""
import torch

from training.model.sam3_multiplex_train import _split_single_video, _SAM2ToSAM3InputAdapter
from training.utils.data_utils import Frame, Object, VideoDatapoint, collate_fn


def test_collation_split_and_sam_adapter_keep_frames_objects_and_absence_together():
    samples=[]
    for video_index,objects in enumerate((2,3)):
        frames=[]
        for frame_index in range(3):
            image=torch.full((3,4,4),10.*video_index+frame_index)
            targets=[]
            for obj in range(objects):
                mask=torch.zeros(4,4,dtype=torch.uint8)
                if not(frame_index==2 and obj==objects-1): mask[obj,frame_index]=1
                targets.append(Object(object_id=100*video_index+obj,
                                      frame_index=1000*video_index+4*frame_index,segment=mask))
            frames.append(Frame(data=image,objects=targets))
        samples.append(VideoDatapoint(frames=frames,video_id=11+video_index,size=(4,4)))
    packed=collate_fn(samples,dict_key='all')
    for video_index,sample in enumerate(samples):
        single=_split_single_video(packed,video_index)
        adapted=_SAM2ToSAM3InputAdapter(single)
        objects=len(sample.frames[0].objects)
        assert single.num_videos==1 and single.num_frames==3
        for t,physical in enumerate(sample.frames):
            torch.testing.assert_close(single.flat_img_batch[t],physical.data,rtol=0,atol=0)
            torch.testing.assert_close(adapted.img_batch.tensors[t],physical.data,rtol=0,atol=0)
            assert adapted.find_inputs[t].img_ids.tolist()==[t]*objects
            for local,obj in enumerate(physical.objects):
                torch.testing.assert_close(adapted.find_targets[t].segments[local],obj.segment.bool(),rtol=0,atol=0)
                assert single.metadata.unique_objects_identifier[t,local].tolist()==[
                    sample.video_id,obj.object_id,obj.frame_index]
                image_index=int(single.flat_obj_to_img_idx[t,local])
                torch.testing.assert_close(single.flat_img_batch[image_index],physical.data,rtol=0,atol=0)
            expected={j for j,obj in enumerate(physical.objects) if obj.segment.any()}
            assert adapted.visible_objects_per_frame[t]==expected
