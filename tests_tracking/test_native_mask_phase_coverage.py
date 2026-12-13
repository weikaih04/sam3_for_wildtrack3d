"""Audit the real SAM phase loader's video identities across chunked resumes.

No videos are decoded: dataset indices are physical manifest record identities.
This checks the production-sized sampler, not a replacement sampler formula.
"""
import json
from collections import Counter

import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from training.dataset import sam2_datasets


class ManifestIdentities(Dataset):
    def __len__(self):
        return 50583

    def __getitem__(self, index):
        return index


def make_loader():
    return sam2_datasets.TorchTrainMixedDataset(
        datasets=[ManifestIdentities()], batch_sizes=[2], num_workers=0,
        shuffle=True, pin_memory=False, drop_last=True, phases_per_epoch=10,
    )


def consumed_ids(loader, phase):
    dl = loader.get_loader(phase).dataloaders[0]
    return [int(dl.dataset.indices[index])
            for batch in dl.batch_sampler for index in batch], dl.dataset.indices


def test_production_manifest_coverage_and_two_phase_resume_identity(monkeypatch):
    actual = [Counter() for _ in range(3)]
    phase_partitions = {}
    for rank in range(8):
        monkeypatch.setattr(
            sam2_datasets, 'DistributedSampler',
            lambda dataset, shuffle, rank=rank: DistributedSampler(
                dataset, shuffle=shuffle, num_replicas=8, rank=rank),
        )
        continuous = make_loader()
        for phase in range(30):
            if phase % 2 == 0:
                resumed = make_loader()
            expected, partition = consumed_ids(continuous, phase)
            restored, restored_partition = consumed_ids(resumed, phase)
            assert restored == expected, (rank, phase)
            assert torch.equal(restored_partition, partition)
            assert len(expected) == 316 * 2
            actual[phase // 10].update(expected)
            if rank == 0:
                phase_partitions[phase] = partition.tolist()

    for epoch in range(3):
        partition = [index for phase in range(10 * epoch, 10 * (epoch + 1))
                     for index in phase_partitions[phase]]
        assert len(partition) == len(set(partition)) == 50583
        assert set(partition) == set(range(50583))
        # Official distributed padding/drop_last can omit a few records in
        # each epoch. Do not describe a full manifest as exact per-epoch coverage.
        assert sum(actual[epoch].values()) == 50560
        assert len(actual[epoch]) / 50583 > 0.998
    assert phase_partitions[0] != phase_partitions[10]
    assert phase_partitions[10] != phase_partitions[20]
    print('PRODUCTION_PHASE_COVERAGE=' + json.dumps({
        'manifest_records': 50583, 'epochs': 3, 'world_size': 8,
        'batch_per_rank': 2, 'total_updates_per_rank': 9480,
        'resumed_and_continuous_indices_equal': True,
        'epochs_detail': [dict(unique_consumed=len(counts),
                               consumed_including_padding=sum(counts.values()),
                               omitted=50583-len(counts),
                               padding_duplicates=sum(counts.values())-len(counts))
                          for counts in actual],
        'unique_consumed_over_three_epochs': len(set().union(*actual)),
        'scope': 'Actual production-sized SAM loader/sampler index audit; '
                 'does not prove runtime decoding or augmentation succeeded.'
    }, sort_keys=True))
