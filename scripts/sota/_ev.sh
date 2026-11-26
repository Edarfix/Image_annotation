#!/bin/bash
# usage: _ev.sh tag  -> odd/all valid per dataset for tag and zero-shot ref
cd /lustre/work/pdl16831/udlf0da1f/Image_annotation; source research/rf100vl_sota/env.sh
for t in "$@"; do for par in odd all; do uv run python scripts/sota/evaluate.py --pred $P/$t --split valid --group dev --name $t --parity $par 2>&1 | grep "mAP" ; python3 - <<P
import json;d=json.load(open("research/rf100vl_sota/results/${t}_dev_valid$([ $par = odd ] && echo _odd).json"))["per_dataset"]
print("   ", " ".join(f"{k[:6]}={100*v['mAP']:.1f}" for k,v in d.items()))
P
done; done
