"""Recompute coherent-window throughput, preserving original timing summaries."""
import argparse
import hashlib
import json
from pathlib import Path
from training.utils.box_timing import summarize_timing


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',type=Path,nargs='+')
    p.add_argument('--warmup-steps',type=int,default=20)
    p.add_argument('--resolution',type=int,default=672)
    a=p.parse_args()
    for directory in a.directories:
        raw=(directory/'timing_ranks.json').read_bytes()
        report=summarize_timing(json.loads(raw),a.warmup_steps,a.resolution)
        report['source_sha256']=hashlib.sha256(raw).hexdigest()
        report['recomputed_from']='timing_ranks.json; original timing_summary.json preserved'
        (directory/'timing_summary_v2.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(experiment=str(directory),frames_per_second=report['frames_per_second'],
                              window_elapsed_seconds=report['window_elapsed_seconds'])))


if __name__=='__main__':main()
