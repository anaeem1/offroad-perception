"""Which RELLIS-3D scans can calibrate a conformal gate, and how many exchangeable units they give.

The pilot (pipeline/conformal_gate.py, conformal_gate_pilot.json) calibrated on the 00001 test block with 5 s
blocks but counted rows, not blocks, in the finite-sample term, so its guarantee is not valid as stated. With
blocks as the units, no threshold exists unless 1 / (n_cal + 1) <= alpha, which ~10 blocks per half cannot meet.
This script lists the scans the lidar model never trained on (official pt_* lists; the released SalsaNext weights
train on pt_train), which of them also tuned the pipeline (00001 val), which have a raw bag here, how fast the
per-scan loss and a monitor score decorrelate (pilot baseline replay), and the smallest alpha each pool allows.

  python -m pipeline.rellis_calibration_pool --out docs/measurements/rellis_calibration_pool.json
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from pipeline.rellis import DATA_ROOT

META = DATA_ROOT / "rellis3d/meta"
SEQS = ("00000", "00001", "00002", "00003", "00004")
TUNED = {"00001": (1047, 2318)}  # val block: fusion, grid extent, memory age, tracker and ego box were chosen on it
# Official full-stack merged bags (RELLIS-3D README, "ROS Bag Download"), GB
BAG_GB = {"00000": 23, "00001": 16, "00002": 28, "00003": 15, "00004": 14}
BLOCK_S = (2, 5)


def split_runs(split):
    """{seq: [(first, last), ...]} contiguous scan ranges of an official lidar split."""
    out = {}
    for line in open(META / f"{split}.lst"):
        seq, _, name = line.split()[0].split("/")
        out.setdefault(seq, []).append(int(name[:6]))
    runs = {}
    for seq, ix in out.items():
        ix = np.sort(ix)
        runs[seq] = [(int(r[0]), int(r[-1])) for r in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1)]
    return runs


def autocorr(x, lags):
    x = np.nan_to_num(x - np.nanmean(x))
    return {f"{k / 10:g}s": round(float(np.corrcoef(x[:-k], x[k:])[0, 1]), 3) for k in lags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=str(DATA_ROOT / "runs/replay_00001_pilot_baseline/frames.jsonl"))
    args = ap.parse_args()
    splits = {s: split_runs(s) for s in ("pt_train", "pt_val", "pt_test")}
    per_seq = {}
    for seq in SEQS:
        held = [(a, b, s) for s in ("pt_val", "pt_test") for a, b in splits[s].get(seq, [])]
        per_seq[seq] = {
            "train_scans": sum(b - a + 1 for a, b in splits["pt_train"].get(seq, [])),
            "held_out_ranges": [{"split": s, "scans": [a, b], "n": b - a + 1,
                                 "tuned_pipeline": TUNED.get(seq) == (a, b)} for a, b, s in sorted(held)],
            "raw_bag_here": (DATA_ROOT / "bags/ros1" / seq).exists(),
            "official_merged_bag_gb": BAG_GB[seq],
        }

    def blocks(ranges, block_s):
        return sum((r["n"]) // (10 * block_s) for r in ranges)

    held = {seq: v["held_out_ranges"] for seq, v in per_seq.items()}
    pools = {
        "00001 test (pilot)": [r for r in held["00001"] if r["split"] == "pt_test"],
        "00001 all held out (val tuned the pipeline)": held["00001"],
        "all held out, lidar only (00000, 00001, 00002)": [r for s in SEQS for r in held[s]],
        "all held out, lidar only, without 00001 val": [r for s in SEQS for r in held[s] if not r["tuned_pipeline"]],
    }
    pool_out = {}
    for name, ranges in pools.items():
        d = {"scans": sum(r["n"] for r in ranges)}
        for b in BLOCK_S:
            n = blocks(ranges, b)
            d[f"blocks_{b}s"] = n
            d[f"min_alpha_half_split_{b}s"] = round(1 / (n // 2 + 1), 4)  # no threshold below this
        pool_out[name] = d

    rows = [json.loads(line) for line in open(args.baseline)]
    loss = np.array([r["err"]["missed"] / r["err"]["gt_lethal"] if r["err"]["gt_lethal"] else np.nan for r in rows])
    dens = np.array([r["monitor"]["density"] for r in rows], float)
    lags = (1, 5, 10, 20, 30, 50, 100, 200)
    out = {"date": datetime.date.today().isoformat(),
           "sequences": per_seq, "pools": pool_out,
           "autocorrelation_00001_test_clean": {"scans": len(rows), "loss_mean": round(float(np.nanmean(loss)), 5),
                                                "loss": autocorr(loss, lags), "density": autocorr(dens, lags)},
           "notes": ["Units are blocks assigned to calibration or test at random, so the guarantee holds over random "
                     "splits of these drives whatever the correlation between blocks; the block length only sets how "
                     "far calibration and test are apart in time. It says nothing about a new drive (see LORO).",
                     "min_alpha: with n_cal units the gate exists only if 1/(n_cal+1) <= alpha; coverage needs alpha "
                     "well above it. The pilot's alpha (clean mean, 0.0198) is below the 00001 minimum at 5 s blocks."]}
    with open(args.out, "w") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"pools": pool_out, "autocorrelation": out["autocorrelation_00001_test_clean"]}, indent=1))


if __name__ == "__main__":
    main()
