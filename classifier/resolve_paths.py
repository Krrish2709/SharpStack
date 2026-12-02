"""Find the downloaded files (layouts of the HF dataset / Drive folder are not documented)
and write them to paths.env. Prints what it found so you can check before submitting jobs."""
import argparse, glob, os, sys
from collections import Counter


def dirs_with(root, pattern):
    c = Counter(os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return c.most_common()


def first(root, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(root, "**", pat), recursive=True))
        if hits:
            return hits[0]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--drive", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    found = {}
    vids = glob.glob(os.path.join(a.raw, "**", "*.mp4"), recursive=True) + glob.glob(os.path.join(a.drive, "**", "*.mp4"), recursive=True)
    xmls = glob.glob(os.path.join(a.raw, "**", "*.xml"), recursive=True)
    found["VIDEOS_ROOT"] = a.raw
    found["ANN_ROOT"] = a.raw
    rm = dirs_with(a.drive, "*_data.txt")
    found["RM_PREDS_DIR"] = rm[0][0] if rm else ""
    found["SAC_WEIGHTS"] = first(a.drive, ["model_ft.pt", "*model_ft*.pt", "*sac*.pt", "*rm*.pt"])
    found["TR_CKPT"] = first(a.drive, ["tr_102.ckpt", "tr_clf.ckpt", "*tr*.ckpt", "*.ckpt"])
    gt = [d for d in glob.glob(os.path.join(a.drive, "**", "instance_crops_gt"), recursive=True) if os.path.isdir(d)]
    found["AUTHORS_GT_DIR"] = gt[0] if gt else ""
    clf = [d for d in glob.glob(os.path.join(a.drive, "**", "*clf_pred*"), recursive=True) if os.path.isdir(d)]
    found["AUTHORS_TR_PREDS"] = clf[0] if clf else ""

    print(f"videos found: {len(vids)}   CVAT xml files found: {len(xmls)}")
    print(f"rm_preds (*_data.txt) files: {rm[0][1] if rm else 0}")
    for k, v in found.items():
        print(f"  {k:17s} = {v or '(not found)'}")
    with open(a.out, "w") as f:
        for k, v in found.items():
            f.write(f'export {k}="{v}"\n')
    print(f"written to {a.out}  (edit it by hand if anything above is wrong)")
    bad = [k for k in ("RM_PREDS_DIR",) if not found[k]]
    if not vids: bad.append("videos")
    if not xmls: bad.append("annotations (.xml)")
    if bad:
        print("[error] missing: " + ", ".join(bad)); sys.exit(1)
    if not found["TR_CKPT"] or not found["SAC_WEIGHTS"]:
        print("[warn] DashCop weights not found: the baseline re-run will be skipped "
              "(the comparison still works if AUTHORS_TR_PREDS was found)")


if __name__ == "__main__":
    main()
