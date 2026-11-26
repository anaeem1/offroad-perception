"""Conformal gate on the RELLIS-3D scans the lidar model never trained on, with the GOOSE protocol (single scans,
lidar only; pipeline/goose_monitor_eval.py --dataset rellis, runs from scripts/slurm/goose_faults.sbatch with
SPLIT=heldout:<sequence>). Replaces the RELLIS pilot (conformal_gate_pilot.json), whose finite-sample term counted
rows instead of exchangeable units: here the units are 5 s blocks (50 consecutive scans of a contiguous held-out
range, all runs of their scans), and alpha is a swept required level as in goose_sites.json.
  0 loss levels: per sequence and run; single-scan lidar-only vs the deployed pipeline on the 00001 test block
  1 AUROC of each signal for unsafe scans (loss above the pooled clean 95th percentile)
  2 same drive: a random half of the blocks calibrates, the other half tests
  3 new drive at a known site: calibrate on two sequences, test on the third (the RELLIS sequences are different
    drives on one campus; between "same drive" and GOOSE's new site)
  4 unseen fault family: calibrate on clean scans and the other families, test on the held-out family
  5 sensitivity: 2 and 3 without the 00001 val block, which tuned the pipeline
  python -m pipeline.rellis_sites --out docs/measurements/rellis_sites.json
"""
import argparse
import datetime
import json

import numpy as np

from pipeline.conformal_gate import evaluate, threshold
from pipeline.goose_monitor_eval import RELLIS_HELD_OUT
from pipeline.pilot_monitors import auroc, fit_logistic
from pipeline.rellis import DATA_ROOT
from pipeline.rellis_calibration_pool import split_runs

RUNS = {"clean": "none", "drop25": "returns lost", "drop50": "returns lost", "drop75": "returns lost",
        "beams32": "fewer rings", "beams16": "fewer rings", "noise10": "range noise", "noise30": "range noise",
        "sector60": "sector blocked", "sector120": "sector blocked"}
SIGNALS = {"density": -1, "near_coverage": -1, "lidar_entropy": 1, "entropy_grid": 1, "mc_mi": 1}  # higher = worse
BLOCK = 50
TUNED = ("00001", 1047, 2318)


def load(pattern):
    starts = {}  # sequence -> sorted starts of its contiguous held-out ranges
    for split in ("pt_val", "pt_test"):
        for seq, ranges in split_runs(split).items():
            starts.setdefault(seq, []).extend(a for a, _ in ranges)
    rows = []
    for seq in RELLIS_HELD_OUT:
        st = sorted(starts[seq])
        for name, fam in RUNS.items():
            for line in open(DATA_ROOT / "runs" / pattern.format(seq=seq, name=name) / "frames.jsonl"):
                f = json.loads(line)
                if f["err"]["gt_lethal"] == 0:
                    continue
                idx = int(f["name"])
                seg = max(a for a in st if a <= idx)
                rows.append({"run": name, "family": fam, "seq": seq, "idx": idx,
                             "block": f"{seq}/{seg}/{(idx - seg) // BLOCK}",
                             "err": f["err"]["missed"] / f["err"]["gt_lethal"], **f["monitor"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="rellis_heldout_{seq}_{name}", help="run directory under <data root>/runs")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--alphas", default="0.05,0.075")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = load(args.pattern)
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    run, fam, seq, block = (np.array([r[k] for r in rows]) for k in ("run", "family", "seq", "block"))
    idx, err = col("idx"), col("err")
    keys = [k for k in SIGNALS if not np.isnan(col(k)).any()]
    sig = {k: SIGNALS[k] * col(k) for k in keys}
    clean = run == "clean"
    alphas = [float(v) for v in args.alphas.split(",")]
    unsafe = err > np.percentile(err[clean], 95)
    block_ix = np.unique(block, return_inverse=True)[1]
    tuned = (seq == TUNED[0]) & (idx >= TUNED[1]) & (idx <= TUNED[2])

    def score_set(cal):
        Z = np.stack([sig[k] for k in keys], 1)
        mu, sd = Z[cal].mean(0), Z[cal].std(0) + 1e-9
        w = fit_logistic((Z[cal] - mu) / sd, unsafe[cal].astype(float))
        out = dict(sig)
        out["learned"] = np.hstack([(Z - mu) / sd, np.ones((len(Z), 1))]) @ w
        out["oracle"] = err
        out["accept all"] = np.zeros(len(err))
        return out

    def gate(S, cal, test, a):
        res = {}
        for k, s in S.items():
            t = np.inf if k == "accept all" else threshold(s[cal], err[cal], a, units=len(np.unique(block_ix[cal])))
            risk, cov = evaluate(s[test], err[test], t)
            res[k] = (risk, cov)
        return res

    def summarise(acc, a):
        return {k: {"mean_risk": round(float(np.mean([r for r, _ in v])), 5),
                    "mean_coverage": round(float(np.mean([c for _, c in v])), 4),
                    "share_above_alpha": round(float(np.mean([r > a for r, _ in v])), 3)} for k, v in acc.items()}

    def half_split(universe):
        ids = np.unique(block[universe])
        half = rng.choice(ids, len(ids) // 2, replace=False)
        in_cal = np.isin(block, half)
        return universe & in_cal, universe & ~in_cal

    def same_drive(universe, a):
        acc = {}
        for _ in range(args.trials):
            cal, test = half_split(universe)
            for k, v in gate(score_set(cal), cal, test, a).items():
                acc.setdefault(k, []).append(v)
        return {"blocks": int(len(np.unique(block[universe]))), **summarise(acc, a)}

    def new_drive(universe, a):
        per = {}
        for s in RELLIS_HELD_OUT:
            cal, test = universe & (seq != s), universe & (seq == s)
            per[s] = {k: {"risk": round(r, 5), "coverage": round(c, 4), "risk_over_alpha": round(r / a, 3)}
                      for k, (r, c) in gate(score_set(cal), cal, test, a).items()}
            per[s]["_calibration_blocks"] = int(len(np.unique(block[cal])))
        names = [k for k in per[RELLIS_HELD_OUT[0]] if not k.startswith("_")]
        summary = {k: {"sequences_above_alpha": int(sum(per[s][k]["risk"] > a for s in per)), "of": len(per),
                       "max_risk_over_alpha": max(per[s][k]["risk_over_alpha"] for s in per),
                       "mean_coverage": round(float(np.mean([per[s][k]["coverage"] for s in per])), 4)} for k in names}
        return summary, per

    def unseen_family(a):
        out = {}
        for f in sorted(set(RUNS.values()) - {"none"}):
            acc = {}
            for _ in range(args.trials):
                cal_b, test_b = half_split(np.ones(len(err), bool))
                cal, test = cal_b & (fam != f), test_b & (fam == f)
                for k, v in gate(score_set(cal), cal, test, a).items():
                    acc.setdefault(k, []).append(v)
            out[f] = summarise(acc, a)
        return out

    everything = np.ones(len(err), bool)
    out = {"date": datetime.date.today().isoformat(), "alphas": alphas, "block_scans": BLOCK, "signals": keys,
           "rows": len(rows), "scans_clean": int(clean.sum()), "blocks": int(block_ix.max() + 1),
           "clean_mean_loss": round(float(err[clean].mean()), 5), "fault_mix_mean_loss": round(float(err.mean()), 5)}
    # 0
    out["per_sequence"] = {s: {"scans": int((clean & (seq == s)).sum()),
                               "clean_loss": round(float(err[clean & (seq == s)].mean()), 5),
                               "fault_mix_loss": round(float(err[seq == s].mean()), 5)} for s in RELLIS_HELD_OUT}
    out["per_run_mean_loss"] = {r: round(float(err[run == r].mean()), 5) for r in RUNS}
    pilot = DATA_ROOT / "runs/replay_00001_pilot_baseline/frames.jsonl"
    if pilot.exists():
        rep = [json.loads(line)["err"] for line in open(pilot)]
        rep = [e["missed"] / e["gt_lethal"] for e in rep if e["gt_lethal"]]
        test_block = clean & (seq == "00001") & (idx <= 1046)
        out["protocol_gap_00001_test"] = {"deployed_pipeline_replay": round(float(np.mean(rep)), 5),
                                          "single_scan_lidar_only": round(float(err[test_block].mean()), 5)}
    # 1
    out["auroc_unsafe"] = {k: {"clean": round(auroc(sig[k][clean], unsafe[clean]), 3),
                               "all runs": round(auroc(sig[k], unsafe), 3)} for k in keys}
    out["by_alpha"] = {}
    for a in alphas:
        res = {"same_drive": same_drive(everything, a)}  # 2
        res["new_drive"], res["new_drive_per_sequence"] = new_drive(everything, a)  # 3
        res["unseen_fault_family"] = unseen_family(a)  # 4
        res["without_00001_val"] = {"same_drive": same_drive(~tuned, a), "new_drive": new_drive(~tuned, a)[0]}  # 5
        out["by_alpha"][str(a)] = res
        print(a, json.dumps({k: v for k, v in res["new_drive"].items()}, indent=0)[:2000])
    with open(args.out, "w") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"clean_mean_loss": out["clean_mean_loss"], "auroc_unsafe": out["auroc_unsafe"],
                      "protocol_gap": out.get("protocol_gap_00001_test")}, indent=1))


if __name__ == "__main__":
    main()
