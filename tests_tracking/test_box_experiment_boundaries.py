from unittest.mock import patch
import torch
import pytest
from training.scripts.train_box_experiment import ExperimentTrainer,PauseAtCheckpoint


def trainer_stub():
    t=object.__new__(ExperimentTrainer)
    t.device='cpu';t.run_deadline=None;t.stop_after_phases=1
    t.saved_phases=0;t.last_saved_epoch=None;t.max_epochs=10
    return t


def test_pause_happens_after_checkpoint_and_rank_sync():
    t=trainer_stub();calls=[]
    with patch('training.trainer.Trainer.save_checkpoint',side_effect=lambda *a:calls.append('saved')),patch('torch.distributed.barrier',side_effect=lambda:calls.append('barrier')),patch('torch.distributed.all_reduce',side_effect=lambda *a,**k:calls.append('reduce')):
        with pytest.raises(PauseAtCheckpoint):t.save_checkpoint(3)
    assert calls==['saved','barrier','reduce']
    assert t.last_saved_epoch==3


def test_final_phase_completes_instead_of_pausing():
    t=trainer_stub()
    with patch('training.trainer.Trainer.save_checkpoint'),patch('torch.distributed.barrier'),patch('torch.distributed.all_reduce'):
        t.save_checkpoint(10)
    assert t.saved_phases==1 and t.last_saved_epoch==10


def test_eight_gpu_presets_compose_and_preserve_training_contract():
    from hydra import compose,initialize_config_module
    from training.utils.train_utils import register_omegaconf_resolvers
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver("times"):
        register_omegaconf_resolvers()
    with initialize_config_module(config_module='training.configs',version_base=None):
        for stage,epochs,memory in [('warmup',1,'teacher'),('distill',10,'predicted')]:
            c=compose(config_name=f'sam3_multiplex/sam31_sav_box_{stage}_8gpu')
            assert c.launcher.gpus_per_node==8
            assert c.trainer.max_epochs==epochs*10
            assert c.trainer.model.memory_source==memory
            assert (c.scratch.resolution,c.scratch.num_frames,c.trainer.model.multiplex_count)==(672,8,16)
            assert c.dataset.multiplier==1
            assert c.trainer.cuda.cudnn_benchmark is False
            assert c.trainer.model.compile_teacher_components is True


def test_cli_and_hydra_import_share_checkpoint_signal_identity():
    import runpy
    from pathlib import Path
    import training.scripts.train_box_experiment as experiment
    alias=runpy.run_path(str(Path(experiment.__file__)),run_name='alternate_entrypoint')
    assert alias['PauseAtCheckpoint'] is experiment.PauseAtCheckpoint


def test_v3_presets_are_separate_and_use_aligned_model():
    from hydra import compose,initialize_config_module
    with initialize_config_module(config_module='training.configs',version_base=None):
        for stage in ('warmup','distill'):
            c=compose(config_name=f'sam3_multiplex/sam31_sav_box_{stage}_v3_8gpu')
            assert c.trainer.model.box_variant=='detector_rect_v3'
            assert c.paths.log_dir.endswith(f'{stage}_v3_8gpu')
            assert c.trainer.model.compile_teacher_components is True
