from torch import nn
import training.model.box_tracking.distillation as module


def test_compilation_uses_official_teacher_hook_after_student_copy(monkeypatch):
    events=[]
    class Teacher(nn.Module):
        def __init__(self,**kwargs):
            super().__init__();self.compile_all_components=False
            self.transformer=nn.Module()
            self.transformer.encoder=nn.Identity()
        def _compile_all_components(self):
            assert self.compile_all_components
            events.append('official_compile')
    class Student(nn.Module):
        def __init__(self,teacher,**kwargs):
            super().__init__()
            assert not teacher.compile_all_components
            events.append('student_copy')
    monkeypatch.setattr(module,'SAM3MultiplexTrain',Teacher)
    monkeypatch.setattr(module,'MultiplexBoxTracker',Student)
    m=module.MultiplexBoxDistillation('unused',compile_teacher_components=True)
    assert events==['student_copy','official_compile']
    assert not m.teacher.training
