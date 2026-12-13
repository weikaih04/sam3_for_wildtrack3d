import pytest
from training.utils.box_timing import summarize_timing


def rank(intervals,images):
    return dict(elapsed=12,rows=[dict(step_interval_seconds=t,images=n,
                                    forward_backward_seconds=.5,peak_bytes=100)
                                for t,n in zip(intervals,images)])


def test_changing_straggler_does_not_double_count_elapsed_time():
    r=[rank([None,10,1],[2,4,8]),rank([None,1,10],[3,5,9])]
    result=summarize_timing(r,0,672)
    assert result['window_elapsed_seconds']==11
    assert result['legacy_sum_step_max_seconds']==20
    assert result['window_frames']==14  # Excludes work starting at final boundary.
    assert result['frames_per_second']==pytest.approx(14/11)


def test_warmup_work_and_final_boundary_work_are_excluded():
    result=summarize_timing([rank([None,100,2,3],[1000,7,11,999])],1,672)
    assert result['window_elapsed_seconds']==5
    assert result['window_frames']==18


def test_inconsistent_rank_coverage_is_rejected():
    with pytest.raises(ValueError,match='same nonempty'):
        summarize_timing([rank([None,1],[8,8]),rank([None,1,1],[8,8,8])],0,672)
