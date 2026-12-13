import json
import numpy as np
import pytest
from PIL import Image
from training.scripts.diagnose_box_tracking import one


def fixture(tmp_path, collapsed):
    root=tmp_path/'annotations'
    for obj in (0,1):
        d=root/'sav_demo'/str(obj);d.mkdir(parents=True)
        for frame in (0,4):
            mask=np.zeros((8,8),dtype=np.uint8)
            mask[1:3,1+4*obj:3+4*obj]=255
            Image.fromarray(mask).save(d/f'{frame:05}.png')
    boxes=[[.125,.125,.375,.375],[.625,.125,.875,.375]]
    if collapsed:boxes[1]=boxes[0]
    record=dict(video='sav_demo',initialized_objects=2,totals=dict(visible=2),
                predictions=[dict(frame='00004',boxes=boxes)])
    path=tmp_path/'sav_demo.json';path.write_text(json.dumps(record))
    return root,path


@pytest.mark.parametrize('collapsed',[False,True])
def test_separated_targets_detect_prediction_collapse(tmp_path,collapsed):
    root,path=fixture(tmp_path,collapsed)
    out=one(path,root)
    assert out['separated_pairs']==1
    assert out['overlapping_predictions']==int(collapsed)
    count,model,static=out['bins']['1-7']
    assert count==2 and static==2
    assert model==(1 if collapsed else 2)


def test_missing_prediction_is_not_silently_ignored(tmp_path):
    root,path=fixture(tmp_path,False)
    record=json.loads(path.read_text());record['predictions']=[]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='Missing prediction'):
        one(path,root)
