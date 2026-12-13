"""Shared checkpoint-boundary signal for both module and CLI entrypoints."""


class PauseAtCheckpoint(Exception):
    """A completed checkpoint is ready; the bounded workload may exit cleanly."""
