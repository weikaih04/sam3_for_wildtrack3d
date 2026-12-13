"""The gallery thumbnail must actually use the requested, scored video frame."""
import json
import sys

import numpy as np
from PIL import Image
import pytest

from training.scripts import render_box_comparison


@pytest.mark.parametrize('requested,expected_frame,expected_color', [
    (None, '00000', (220, 20, 20)),
    (1, '00004', (20, 220, 20)),
    (12, '00008', (20, 20, 220)),
])
def test_rendered_poster_pixels_and_metadata_match_requested_frame(
        tmp_path, monkeypatch, requested, expected_frame, expected_color):
    root = tmp_path/'data'
    video = 'sav_fixture'
    frames = ['00000', '00004', '00008']
    images = root/'JPEGImages_24fps'/video
    images.mkdir(parents=True)
    for frame, color in zip(frames, [(220,20,20), (20,220,20), (20,20,220)]):
        Image.new('RGB', (160,90), color).save(images/f'{frame}.jpg')
        for obj, (xs, ys) in enumerate(((slice(10,30),slice(10,30)), (slice(90,120),slice(40,70)))):
            directory = root/'Annotations_6fps'/video/f'{obj:02d}'
            directory.mkdir(parents=True, exist_ok=True)
            mask = np.zeros((90,160), dtype=np.uint8)
            mask[ys,xs] = 255
            Image.fromarray(mask).save(directory/f'{frame}.png')
    sources = []
    for kind in ('head','native_mask','original_mask'):
        directory = tmp_path/kind
        directory.mkdir()
        (directory/'summary.json').write_text(json.dumps({
            'protocol':'synthetic renderer fixture only', 'image_size':1008,
            'videos':1, 'max_frames':0, 'mean_visible_iou':.6,
            'success50':.5, 'presence_f1':.8}))
        record = {'video':video,'initialized_objects':2,'object_ids':['00','01'],
                  'totals':{'visible':4,'iou_sum':2.4},
                  'predictions':[{'frame':frame,'boxes':[[.1,.1,.3,.3],[.55,.45,.8,.8]],
                                  'scores':[.9,.8]} for frame in frames]}
        (directory/f'{video}.json').write_text(json.dumps(record))
        sources.append(directory)
    encoders = []
    class Stream:
        def __init__(self): self.frames = 0; self.closed = False
        def write(self, data): self.frames += 1; return len(data)
        def close(self): self.closed = True
    class Encoder:
        def __init__(self, *args, **kwargs): self.stdin = Stream(); encoders.append(self)
        def wait(self): return 0
    monkeypatch.setattr(render_box_comparison.subprocess,'Popen',Encoder)
    output = tmp_path/'gallery'
    argv = ['renderer','--root',str(root),'--student',str(sources[0]),
            '--teacher-box',str(sources[1]),'--teacher-mask',str(sources[2]),'--output',str(output)]
    if requested is not None: argv += ['--poster-frame-index',str(requested)]
    monkeypatch.setattr(sys,'argv',argv)
    render_box_comparison.main()
    assert len(encoders)==1 and encoders[0].stdin.frames==3 and encoders[0].stdin.closed
    selection = json.loads((output/'selection.json').read_text())
    assert selection['poster_frame_index']==(requested or 0)
    assert selection['videos'][0]['initial_frame']=='00000'
    assert selection['videos'][0]['first_evaluated_frame']=='00000'
    assert selection['videos'][0]['poster_frame']==expected_frame
    with Image.open(output/f'{video}.jpg') as poster:
        # Interior of the first RGB panel, away from boxes, text and JPEG
        # chroma blocks adjoining colored outlines.
        observed = poster.getpixel((220,197))
    assert all(abs(a-b)<8 for a,b in zip(observed,expected_color)), observed
