"""Stream SA-V into annotated JPEG frames, preserving original 24-fps IDs.
Run on a compute node. Only the manual annotation baseline is prepared.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import cv2


def prepare_video(video, output):
    annotation = video.with_name(video.stem + '_manual.json')
    data = json.loads(annotation.read_text())
    rows = data['masklet']
    frames = output / 'frames' / video.stem
    marker = frames / '.complete.json'
    if marker.exists():
        return json.loads(marker.read_text())
    frames.mkdir(parents=True, exist_ok=True)
    ann_dir = output / 'annotations'; ann_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError(f'Cannot open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps - 24) > 0.1:
        cap.release(); raise ValueError(f'Expected 24 fps: {video}: {fps}')
    i = saved = total_bytes = 0
    start = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if i % 4 == 0 and i // 4 < len(rows):
                target = frames / f'{i:05d}.jpg'
                if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise IOError(f'Failed writing {target}')
                total_bytes += target.stat().st_size; saved += 1
            i += 1
    finally:
        cap.release()
    if saved != len(rows):
        raise ValueError(f'{video}: decoded {saved} annotated frames, expected {len(rows)}')
    shutil.copy2(annotation, ann_dir / annotation.name)
    result = dict(video=video.stem, frames=saved, jpeg_bytes=total_bytes,
                  seconds=time.monotonic()-start)
    temp = marker.with_suffix('.tmp'); temp.write_text(json.dumps(result)); temp.replace(marker)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=100, help='Pilot sample count; 0 means all')
    args = parser.parse_args()
    if args.limit < 0: parser.error('--limit must be nonnegative')
    videos = sorted(args.source.rglob('*.mp4'))
    if args.limit: videos = videos[:args.limit]
    if not videos: raise ValueError('No MP4 files found')
    if len({v.stem for v in videos}) != len(videos): raise ValueError('Duplicate video IDs')
    records = [prepare_video(v, args.output) for v in videos]
    manifest = args.output / 'train.txt'
    # A pilot does not replace an existing full manifest.
    manifest = manifest if not manifest.exists() else args.output / 'prepared_subset.txt'
    manifest.write_text(''.join(r['video']+'\n' for r in records))
    print(json.dumps(dict(videos=len(records), frames=sum(r['frames'] for r in records),
                         jpeg_GB=sum(r['jpeg_bytes'] for r in records)/1e9,
                         serial_seconds=sum(r['seconds'] for r in records),
                         manifest=str(manifest)), indent=2))

if __name__ == '__main__': main()
