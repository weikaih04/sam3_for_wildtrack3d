"""Distributed throughput from one coherent window per rank.

Summing the slowest rank separately at every step can count overlapping waits
twice when the slow rank changes. Use the maximum complete-window duration.
"""
import numpy as np


def summarize_timing(gathered, warmup_steps, resolution):
    if not gathered or len({len(r['rows']) for r in gathered}) != 1:
        raise ValueError('Every rank must report the same nonempty step coverage')
    count=len(gathered[0]['rows']);begin=warmup_steps
    if begin < 0 or count <= begin+1:
        raise ValueError('Insufficient steady-state steps')
    windows=[]
    for rank in gathered:
        intervals=[row['step_interval_seconds'] for row in rank['rows'][begin+1:count]]
        if any(t is None or not np.isfinite(t) or t <= 0 for t in intervals):
            raise ValueError('Missing or invalid step interval')
        windows.append(sum(intervals))
    # Intervals from start(begin) to start(last) cover work at begin..last-1.
    frames=sum(sum(row['images'] for row in r['rows'][begin:count-1]) for r in gathered)
    step_max=[max(r['rows'][i]['step_interval_seconds'] for r in gathered) for i in range(begin+1,count)]
    fb=[max(r['rows'][i]['forward_backward_seconds'] for r in gathered) for i in range(begin,count)]
    peaks=[row['peak_bytes'] for r in gathered for row in r['rows'] if 'peak_bytes' in row]
    elapsed=max(windows)
    return dict(state='passed',world_size=len(gathered),steps=count,warmup_steps=begin,
        forward_backward_median_seconds=float(np.median(fb)),
        forward_backward_p90_seconds=float(np.percentile(fb,90)),
        step_median_seconds=float(np.median(step_max)),step_p90_seconds=float(np.percentile(step_max,90)),
        window_frames=frames,window_elapsed_seconds=elapsed,per_rank_window_seconds=windows,
        legacy_sum_step_max_seconds=sum(step_max),
        frames_per_second=frames/elapsed,
        input_vision_patch_tokens_per_second=frames*(resolution//14)**2/elapsed,
        end_to_end_seconds=max(r['elapsed'] for r in gathered),
        run_scope='Trainer.run including first-step compilation and checkpoints; excludes construction, loading and initial student export',
        peak_gpu_bytes=max(peaks) if peaks else None,
        timing_formula='frames in steps warmup..last-1 / max_rank(sum of start-to-start intervals warmup+1..last)',
        mfu=None,mfu_note='Branch-aware FLOP count required; input patch positions are not useful object tokens')
