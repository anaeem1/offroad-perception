"""Read labels saved by tools/bev_labeler.html (format bev-labels/1) as grids in the pipeline's orientation.

Values: 0 unlabelled, 1 passable, 2 lethal, 3 unsure (left out of the loss). The safety loss of a predicted grid
is the share of labelled-lethal cells it reports free (cost < 50), as run_replay computes it from RELLIS labels.

  python -m pipeline.bev_labels summary --labels labels.json
  python -m pipeline.bev_labels compare --labels labels_person.json --reference labels_gt.json [--out x.json]
compare: per scan and in total, how a label set's lethal cells agree with a reference (another labeller, or the
RELLIS-3D ground truth from bev_label_export --oracle-labels), over cells both labelled and neither marked unsure.
"""
import argparse
import json

import numpy as np

from pipeline.bev_label_export import LETHAL, UNSURE, from_screen, unb64

FREE_BELOW = 50  # cost < 50 is "free" in the loss (run_replay err["missed"])


def load(path, n=200):
    """{scan id: {"labels": (n, n) uint8 in grid orientation [y index, x index], "reviewed", "seconds", ...}}"""
    obj = json.load(open(path))
    assert obj.get("format") == "bev-labels/1", obj.get("format")
    out = {}
    for sid, e in obj["scans"].items():
        out[sid] = {**{k: v for k, v in e.items() if k != "labels"}, "labels": from_screen(unb64(e["labels"], "u1", n))}
    return obj, out


def loss(pred_cost, labels):
    """Share of labelled-lethal cells the predicted grid reports free; None if the scan has no lethal cells."""
    lethal = labels == LETHAL
    return float((lethal & (pred_cost < FREE_BELOW)).sum() / lethal.sum()) if lethal.any() else None


def agreement(a, ref):
    both = (a > 0) & (ref > 0) & (a != UNSURE) & (ref != UNSURE)
    la, lr = both & (a == LETHAL), both & (ref == LETHAL)
    tp = int((la & lr).sum())
    return {"cells": int(both.sum()), "lethal": int(la.sum()), "ref_lethal": int(lr.sum()), "both_lethal": tp,
            "recall": tp / lr.sum() if lr.any() else None, "precision": tp / la.sum() if la.any() else None,
            "iou": tp / (la | lr).sum() if (la | lr).any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("summary", "compare"))
    ap.add_argument("--labels", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--out")
    args = ap.parse_args()
    meta, lab = load(args.labels)
    if args.cmd == "summary":
        rev = [e for e in lab.values() if e.get("reviewed")]
        out = {"bundle": meta["bundle"], "labeller": meta.get("labeller"), "scans": len(lab), "reviewed": len(rev),
               "seconds_per_reviewed_scan_median": float(np.median([e.get("seconds", 0) for e in rev])) if rev else None,
               "lethal_cells_per_scan_median": float(np.median([(e["labels"] == LETHAL).sum() for e in lab.values()])),
               "unsure_cells_total": int(sum((e["labels"] == UNSURE).sum() for e in lab.values())),
               "changed_from_prefill_median": float(np.median([e.get("changed_cells", 0) for e in lab.values()]))}
    else:
        _, ref = load(args.reference)
        common = sorted(set(lab) & set(ref))
        per = {sid: agreement(lab[sid]["labels"], ref[sid]["labels"]) for sid in common}
        tot = {k: sum(p[k] for p in per.values()) for k in ("cells", "lethal", "ref_lethal", "both_lethal")}
        tot.update({"recall": tot["both_lethal"] / max(tot["ref_lethal"], 1),
                    "precision": tot["both_lethal"] / max(tot["lethal"], 1),
                    "iou": tot["both_lethal"] / max(tot["lethal"] + tot["ref_lethal"] - tot["both_lethal"], 1)})
        out = {"labels": args.labels, "reference": args.reference, "scans": len(common), "total": tot, "per_scan": per}
    text = json.dumps(out, indent=1, default=float)
    if args.out:
        open(args.out, "w").write(text + "\n")
    print(text if args.cmd == "summary" else json.dumps({"scans": out["scans"], "total": out["total"]}, indent=1))


if __name__ == "__main__":
    main()
