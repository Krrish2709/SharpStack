#!/bin/bash
# Install dependencies, download RideSafe-400 and DashCop's evaluation code (needs internet; run once).
source "$(dirname "$0")/common.sh"
pip install -r requirements.txt
# DashCop: only its tr_eval.py scorer is used (patched at run time by classifier/patch_dashcop.py)
if [ ! -d third_party/DashCop ]; then
  git clone https://github.com/dash-cop/DashCop.git third_party/DashCop
  (cd third_party/DashCop && git checkout -q f3980c91ac9bec4826f693af9ab72d529a18a735)
fi
# RideSafe-400 (~38 GB). If the dataset is gated, accept its terms on Hugging Face and run `huggingface-cli login` first.
if [ -z "$(find -L data/RideSafe-400 -name '*.mp4' -print -quit 2>/dev/null)" ]; then
  huggingface-cli download DeepBug/RideSafe-400 --repo-type dataset --local-dir data/RideSafe-400
  find data/RideSafe-400 -name "*.zip" | while read z; do [ -d "${z%.zip}" ] || unzip -q -o "$z" -d "${z%.zip}"; done
fi
mkdir -p work/drive_unused
python classifier/resolve_paths.py --raw data/RideSafe-400 --drive work/drive_unused --out work/paths.env
python -c "import torchvision; torchvision.models.convnext_tiny(weights='IMAGENET1K_V1'); torchvision.models.convnext_small(weights='IMAGENET1K_V1'); torchvision.models.resnet50(weights='IMAGENET1K_V2'); print('ImageNet weights cached')"
echo "setup done"
