"""The phase watcher must not evaluate an old or incomplete checkpoint."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.scripts import evaluate_joint_after_phase as dispatch


def setup_run(tmp_path, monkeypatch, phase=10):
    train = tmp_path/'train'
    (train/'checkpoints').mkdir(parents=True)
    (train/'run_status.json').write_text(json.dumps(dict(state='paused_at_checkpoint', saved_phase=phase)))
    checkpoint = train/'checkpoints/checkpoint_10.pt'
    checkpoint.write_bytes(b'test checkpoint placeholder; never loaded as weights')
    output = tmp_path/'eval'
    monkeypatch.setattr('sys.argv', ['watch', '--steps', '100.2', '101.3',
        '--train-dir', str(train), '--output-root', str(output), '--phase', '10'])
    return checkpoint, output


def test_finished_steps_with_stale_status_do_not_launch_eval(tmp_path, monkeypatch):
    setup_run(tmp_path, monkeypatch, phase=1)
    monkeypatch.setattr(dispatch.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=''))
    monkeypatch.setattr(dispatch.subprocess, 'Popen', lambda *a, **kw: pytest.fail('Must not launch evaluation'))
    with pytest.raises(RuntimeError, match='without expected saved phase'):
        dispatch.main()


def test_missing_immutable_checkpoint_does_not_launch_eval(tmp_path, monkeypatch):
    checkpoint, _ = setup_run(tmp_path, monkeypatch)
    checkpoint.unlink()
    monkeypatch.setattr(dispatch.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=''))
    monkeypatch.setattr(dispatch.subprocess, 'Popen', lambda *a, **kw: pytest.fail('Must not launch evaluation'))
    with pytest.raises(RuntimeError, match='numbered checkpoint is missing'):
        dispatch.main()


@pytest.mark.parametrize('videos', [32, 155])
def test_observation_timeout_and_live_steps_are_waited_out(tmp_path, monkeypatch, videos):
    import sys
    checkpoint, output = setup_run(tmp_path, monkeypatch)
    sys.argv.extend(['--videos', str(videos)])
    observations = iter([dispatch.subprocess.TimeoutExpired('squeue', 20),
                         SimpleNamespace(stdout='100.2\n101.3\n'), SimpleNamespace(stdout='')])
    sleeps, commands = [], []
    def observe(*args, **kwargs):
        value = next(observations)
        if isinstance(value, Exception):
            raise value
        return value
    def launch(command, **kwargs):
        assert len(sleeps) == 2
        assert command[0] == 'srun'
        commands.append(command)
        destination = Path(command[-2])
        destination.mkdir()
        (destination/'summary.json').write_text(json.dumps(dict(
            joint_checkpoint=str(checkpoint), videos=int(command[-1]), image_size=1008)))
        return SimpleNamespace(wait=lambda: 0)
    monkeypatch.setattr(dispatch.subprocess, 'run', observe)
    monkeypatch.setattr(dispatch.subprocess, 'Popen', launch)
    monkeypatch.setattr(dispatch.time, 'sleep', sleeps.append)
    dispatch.main()
    assert [command[1] for command in commands] == ['--jobid=100', '--jobid=101']
    assert [command[-3] for command in commands] == ['box_head', 'mask']
    result = json.loads((output/'phase10_eval_dispatch.json').read_text())
    assert result['state'] == 'evaluations_complete'
