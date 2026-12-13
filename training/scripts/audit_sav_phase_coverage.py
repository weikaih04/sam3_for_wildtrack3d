"""Audit planned video-index coverage and phase resume, without decoding videos.

This validates sampler assignments, not actual successful samples: dataset retry
and augmentation resampling can substitute another video at runtime.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
import training.dataset.sam2_datasets as mixed
from training.dataset.utils import RepeatFactorWrapper


class IndexDataset(Dataset):
    def __init__(self, count):
        self.repeat_factors = torch.ones(count)
    def __len__(self):
        return len(self.repeat_factors)
    def __getitem__(self, index):
        return int(index)


def make_loader(count):
    return mixed.TorchTrainMixedDataset(
        [RepeatFactorWrapper(IndexDataset(count))], [1], num_workers=0,
        shuffle=True, pin_memory=False, drop_last=True, phases_per_epoch=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    count = len(rows)
    assert len({r['video_id'] for r in rows}) == count
    assert all(r['split'] == 'train' for r in rows)
    epochs = [Counter() for _ in range(3)]
    phases = []
    for rank in range(16):
        mixed.DistributedSampler = lambda dataset, shuffle: DistributedSampler(
            dataset, num_replicas=16, rank=rank, shuffle=shuffle)
        loader = make_loader(count)
        for phase in range(30):
            data = loader.get_loader(phase).dataloaders[0]
            indices = [data.dataset[i] for batch in data.batch_sampler for i in batch]
            epochs[phase // 10].update(indices)
            if rank == 0:
                resumed = make_loader(count).get_loader(phase).dataloaders[0]
                resumed_indices = [resumed.dataset[i] for batch in resumed.batch_sampler for i in batch]
                assert indices == resumed_indices, f'Resume changed phase {phase}'
                phases.append(dict(phase=phase, steps_per_rank=len(indices)))
    for counts in epochs:
        assert set(counts) == set(range(count)), 'Missing planned video indices'
    report = dict(passed=True, manifest=str(args.manifest), unique_training_videos=count,
                  world_size=16, clips_per_rank_step=1, phases_per_data_epoch=10,
                  resume_assignments_equal=True, phases=phases,
                  epochs=[dict(unique_videos=len(c), scheduled_clips=sum(c.values()),
                               padding_repeats=sum(c.values())-len(c)) for c in epochs],
                  limitation='Planned sampler coverage only. Runtime retries/resampling and decoded frame coverage are not certified.')
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'phases'}), flush=True)


if __name__ == '__main__':
    main()
