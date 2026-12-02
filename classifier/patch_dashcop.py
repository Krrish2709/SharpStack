"""Make runnable copies of DashCop's own evaluation scripts without changing their logic.

The released scripts hard-code the authors' cluster paths, tr_eval.py imports a
get_matches() that only exists in hnh_eval.py, and both load every video frame into RAM
just to draw debug images. We only swap paths (via env vars), inject get_matches verbatim
from hnh_eval.py, and stub out the debug-image I/O. Every replacement is asserted, so a
changed upstream file fails loudly instead of silently evaluating something else.
"""
import os, sys

TR_PRELUDE = '''
import numpy as _np
class _NoCap:
    def read(self): return False, None
    def release(self): pass
class _LazyFrames(list):
    def append(self, x): pass
    def __getitem__(self, i): return _np.zeros((8, 8, 3), _np.uint8)
def _noop_imwrite(*a, **k): return True
'''

TORCH_PRELUDE = '''
import torch as _torch
_orig_load = _torch.load
def _load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)
_torch.load = _load
'''


def _sub(text, old, new, count=None):
    n = text.count(old)
    assert n >= 1, f"patch target not found: {old[:80]!r}"
    if count is not None:
        assert n == count, f"expected {count} occurrences of {old[:60]!r}, found {n}"
    return text.replace(old, new)


def get_matches_src(dashcop):
    src = open(os.path.join(dashcop, "inference", "evaluation", "hnh_eval.py")).read()
    i = src.index("def get_matches(")
    j = src.index("\n\nall_helmets_frame_gt", i)
    return src[i:j] + "\n"


def make_tr_eval(dashcop, out_path):
    src = open(os.path.join(dashcop, "inference", "evaluation", "tr_eval.py")).read()
    src = _sub(src, "from instance_funcs import *", TR_PRELUDE + get_matches_src(dashcop), 1)
    src = _sub(src, 'glob.glob("/ssd_scratch/cvit/keshav/dashcop/Video_set_1/instance_crops_gt/*.txt")',
               'sorted(glob.glob(os.path.join(os.environ["GT_DIR"], "*.txt")))', 1)
    src = _sub(src, '"/ssd_scratch/cvit/keshav/dashcop/Video_set_1/instance_crops_newww_clf_pred_102/" + file.split(\'/\')[-1]',
               'os.path.join(os.environ["PRED_DIR"], file.split(\'/\')[-1])', 1)
    src = _sub(src, "        all_frames = []\n", "        all_frames = _LazyFrames()\n", 1)
    src = _sub(src, "cap = cv2.VideoCapture(vid_path)", "cap = _NoCap()", 1)
    src = _sub(src, "cv2.imwrite(", "_noop_imwrite(")
    open(out_path, "w").write(src)


def make_clf_infer(dashcop, out_path):
    src = open(os.path.join(dashcop, "inference", "evaluation", "clf_infer.py")).read()
    inf = os.path.join(os.path.abspath(dashcop), "inference")
    head = (f"import sys, os, json\nsys.path.insert(0, {inf!r})\nsys.path.insert(0, {os.path.join(inf, 'pipeline_comp')!r})\n"
            + TORCH_PRELUDE + '_VIDEO_MAP = json.load(open(os.environ["VIDEO_MAP"]))\n')
    src = head + src
    src = _sub(src, 'rm_preds = glob.glob("/ssd_scratch/cvit/Video_set_1/rm_preds/*_data.txt")',
               'rm_preds = sorted(glob.glob(os.path.join(os.environ["RM_PREDS_DIR"], "*_data.txt")))', 1)
    src = _sub(src, "model = give_yolo_model(num_classes=4)",
               'model = give_yolo_model(weights=os.environ["SAC_WEIGHTS"], num_classes=4)', 1)
    src = _sub(src, 'model_to_load = torch.load("tr_102.ckpt")', 'model_to_load = torch.load(os.environ["TR_CKPT"])', 1)
    src = _sub(src, 'out_txt_preds = "./instance_crops_newww_clf_pred_102/"', 'out_txt_preds = os.environ["OUT_DIR"]', 1)
    src = _sub(src, 'video_path = "/ssd_scratch/cvit/dashcop/Video_set_1/videos/" + f"{vid_name}.mp4"',
               'video_path = _VIDEO_MAP.get(vid_name, "")', 1)
    open(out_path, "w").write(src)


if __name__ == "__main__":
    dashcop, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    make_tr_eval(dashcop, os.path.join(outdir, "tr_eval_patched.py"))
    make_clf_infer(dashcop, os.path.join(outdir, "clf_infer_patched.py"))
    print("patched scripts written to", outdir)
