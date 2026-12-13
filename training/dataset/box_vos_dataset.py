"""Fixed-initial-box training policy applied after spatial augmentation.

Unlike dynamic mask tracking, a fixed box tracker cannot initialize an object
whose first-frame mask disappeared during resize/crop. Keep first-visible IDs
consistently throughout the clip; resample only if no initial object remains.
"""
import logging
import random
from training.dataset.vos_dataset import VOSDataset,MAX_RETRIES


def retain_initial_visible_objects(datapoint):
    visible={obj.object_id for obj in datapoint.frames[0].objects
             if obj.segment is not None and bool(obj.segment.any())}
    if not visible:
        return False
    for frame in datapoint.frames:
        frame.objects=[obj for obj in frame.objects if obj.object_id in visible]
    return True


class InitialBoxVOSDataset(VOSDataset):
    def _get_datapoint(self,idx):
        for attempt in range(MAX_RETRIES):
            sample=super()._get_datapoint(idx)
            if retain_initial_visible_objects(sample):
                return sample
            if not self.training:
                raise ValueError('No visible initial object after transforms')
            logging.warning('Resampling video %s: no visible initial object after transforms',sample.video_id)
            idx=random.randrange(len(self.video_dataset))
        raise RuntimeError('Unable to sample a visible initial box after bounded retries')
