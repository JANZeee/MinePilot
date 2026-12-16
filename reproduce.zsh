#!/bin/zsh
# Pure numerical reproduction. Does not open the game or move the pointer.
set -eu
cd "${0:A:h}"
PY=.venv/bin/python
out=${1:-runs/reproduce-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
"$PY" -m minepilot train --level beginner -n 3500 --seed 71 --lr .035 --save-every 500 --port -1 --out "$out/foundation"
"$PY" -m minepilot train --level intermediate -n 2000 --lr .018 --save-every 500 --resume "$out/foundation/latest.npz" --port -1 --out "$out/transfer"
"$PY" -m minepilot train --level advanced -n 1800 --lr .019 --save-every 600 --resume "$out/transfer/latest.npz" --port -1 --out "$out/advanced"
"$PY" - "$out/advanced/latest.npz" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as new, np.load("weights/pretrained.npz") as old:
    print("updates", int(new["updates"]))
    print("max |delta| vs delivered offline weights",abs(new["weights"]-old["weights"]).max())
PY
