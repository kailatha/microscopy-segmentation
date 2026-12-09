"""Collect metrics.json (test split) of all runs into one table (results.csv + printed markdown)."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
rows, cols = [], None
for m in sorted(root.glob("*/metrics.json")):
    res = json.loads(m.read_text()).get("test")
    if not res:
        continue
    if cols is None:
        main = ["mDSC", "dice", "iou", "image_class_accuracy", "obj_f1@0.5"]
        cols = [c for c in main if c in res] + [c for c in res if c.startswith("dice[")]
    rows.append([m.parent.name] + [res.get(c, float("nan")) for c in cols])
if not rows:
    sys.exit(f"no metrics.json found under {root}")
print("| run | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for r in rows:
    print(f"| {r[0]} | " + " | ".join(f"{v:.4f}" for v in r[1:]) + " |")
with open(root / "results.csv", "w") as f:
    f.write("run," + ",".join(f'"{c}"' for c in cols) + "\n")
    for r in rows:
        f.write(",".join([r[0]] + [f"{v:.6f}" for v in r[1:]]) + "\n")
print(f"saved {root / 'results.csv'}")
