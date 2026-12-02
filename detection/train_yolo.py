#!/usr/bin/env python3
"""train_yolo.py -- resumable Ultralytics training launcher.

- Starts a fresh run, or resumes from <project>/<name>/weights/last.pt if it exists.
- Retries checkpoint writes that fail with 'OSError: [Errno 14] Bad address' (seen on network file systems)
  (Path.write_bytes is patched; Ultralytics saves last/best/epochN.pt through it).
- If training itself dies with Errno 14, it resumes from last.pt (up to --max-restarts times).
- Writes <run>/DONE when training completes, so a re-run exits immediately.

Usage: python detection/train_yolo.py --project runs/detector --name base_yolov8m -- model=yolov8m.pt data=... epochs=7 ...
"""
import argparse, errno, pathlib, sys, time

_orig_write_bytes = pathlib.Path.write_bytes


def _retry_write_bytes(self, data, _tries=8):
    for i in range(_tries):
        try:
            return _orig_write_bytes(self, data)
        except OSError as e:
            if e.errno != errno.EFAULT or i == _tries - 1:
                raise
            print(f"[train_yolo] write_bytes({self}) failed with Errno 14, retry {i + 1}", flush=True)
            time.sleep(2 * (i + 1))


pathlib.Path.write_bytes = _retry_write_bytes


def parse_kv(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v); break
            except ValueError:
                pass
        else:
            v = {"True": True, "False": False}.get(v, v)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", default="detect")
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("kv", nargs="*")
    a = ap.parse_args()
    kv = parse_kv(a.kv)
    project = pathlib.Path(a.project).resolve()
    run = project / a.name
    last, done = run / "weights" / "last.pt", run / "DONE"
    if done.exists():
        print("[train_yolo] DONE marker present; nothing to do"); return 0

    from ultralytics import YOLO
    for attempt in range(a.max_restarts + 1):
        try:
            if last.exists():
                print(f"[train_yolo] resuming from {last}", flush=True)
                YOLO(str(last)).train(resume=True)
            else:
                model = kv.pop("model")
                print(f"[train_yolo] fresh start from {model}", flush=True)
                YOLO(model, task=a.task).train(project=str(project), name=a.name, exist_ok=True, **kv)
            done.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            print("[train_yolo] training complete", flush=True)
            return 0
        except OSError as e:
            if e.errno != errno.EFAULT or attempt == a.max_restarts:
                raise
            print(f"[train_yolo] Errno 14 during training ({e}); restart {attempt + 1} from last.pt", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
