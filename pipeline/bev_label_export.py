"""Export scans as a labelling bundle for tools/bev_labeler.html: per scan, top-down layers of the 40 m grid
(height above local ground, point count, remission) and optionally a camera image.

The labeller marks each cell lethal / passable / unsure on the same grid the pipeline builds (pipeline/bev.py,
same ego filter, z band and ground window), so a labelled scan gives the safety loss directly: truly lethal cells
the pipeline reports free (cost < 50). The tool prefills from the height layer (lethal above a height the labeller
picks, default 1.0 m, or none; other observed cells passable) and the labeller corrects it (rules in the tool).
The prefill never comes from the model under evaluation: correcting its output would hide the misses we measure.

Sources:
  RELLIS-3D scans:  python -m pipeline.bev_label_export --rellis 00001 --scans 0:1047 --pick 50 \
                        --out <dir>/bundle.json [--oracle-labels <dir>/labels_gt.json]
  any ROS 2 bag:    python -m pipeline.bev_label_export --bag <bag dir> --cloud-topic /points --pick 50 \
                        [--image-topic /camera/image_raw] [--lidar-to-base x,y,z,roll,pitch,yaw] --out <dir>/bundle.json
--pick spreads the scans evenly over the range: labels spread across a drive calibrate a new site, its first
scans do not (goose_sites.json). --oracle-labels (RELLIS only) writes the ground truth in the tool's label format,
for checking the round trip, and --effort-out how much of each prefill a labeller would have to correct.
"""
import argparse
import base64
import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.bev import GridParams, build_grid, cell_index, load_costs, outside_ego
from pipeline.fusion import ONTO_INDEX, ONTOLOGY_IDS
from pipeline.geometry import T_root_frame, apply, make_T, tf_graph
from pipeline.rellis import image_frames, load_scan_labels, scan_paths

PASSABLE, LETHAL, UNSURE = 1, 2, 3  # 0 = unlabelled
OVERHEAD = 32767  # height_mm of a cell whose points are all more than clearance_m above ground (tree canopy)
REPO = Path(__file__).resolve().parents[1]
ONTO_LUT = np.array([ONTO_INDEX.get(k, 0) for k in range(1 << 16)])
COST_LUT = load_costs()[0]


def to_screen(a):
    """Grid array [y index, x index] -> screen [row, col] with +x (forward) up and +y (left) left."""
    return np.ascontiguousarray(a[::-1, ::-1].T)


def from_screen(s):
    return np.ascontiguousarray(s.T[::-1, ::-1])


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def unb64(s, dtype, n):
    return np.frombuffer(base64.b64decode(s), dtype=dtype).reshape(n, n)


def base_points(xyz_lidar, T_base_lidar):
    """Valid lidar points (nonzero) -> base_link, the machine's own returns dropped (as run_replay)."""
    valid = np.flatnonzero(np.abs(xyz_lidar).sum(1) > 0)
    base = apply(T_base_lidar, xyz_lidar[valid])
    keep = outside_ego(base)
    return valid[keep], base[keep]


def layers(base, remission, gp):
    """Height above local ground (pipeline definition), point count and mean remission per cell."""
    probs = np.zeros((len(base), len(ONTOLOGY_IDS)), np.float32)
    probs[:, ONTO_INDEX[1]] = 1.0  # one non-exempt class: the grid's height check alone decides lethal
    g = build_grid(base, probs, np.zeros(len(base), bool), gp, COST_LUT)
    ij, inside = cell_index(base[:, :2], gp)
    keep = inside & (base[:, 2] > gp.z_min) & (base[:, 2] < gp.z_max)
    flat = ij[keep, 1] * gp.n + ij[keep, 0]
    count = np.bincount(flat, minlength=gp.n ** 2)
    rem = np.bincount(flat, weights=remission[keep], minlength=gp.n ** 2) / np.maximum(count, 1)
    observed = g.source_flags > 0  # canopy-only cells are observed but have no height (all points above clearance)
    height = np.where(np.isnan(g.height), np.where(observed, OVERHEAD, -32768), np.clip(np.round(g.height * 1000), -32767, 32766))
    return {"height_mm": height.astype(np.int16), "count": np.minimum(count, 65535).reshape(gp.n, gp.n).astype(np.uint16),
            "remission": np.round(255 * np.clip(rem, 0, 1)).reshape(gp.n, gp.n).astype(np.uint8)}


def prefill(height_mm, threshold_m):
    """The tool's prefill (tools/bev_labeler.html prefillFrom): lethal above threshold_m (None: no lethal).
    Overhead-only cells are lethal at any threshold: the cost table and the RELLIS-3D ground truth make canopy
    cells lethal (class tree)."""
    observed = height_mm > -32768
    lethal = observed & (height_mm > threshold_m * 1000) if threshold_m is not None else np.zeros_like(observed)
    return np.where(lethal, LETHAL, np.where(observed, PASSABLE, 0)).astype(np.uint8)


PREFILLS = (0.3, 0.5, 1.0, 1.5, 2.0, None)


def correction_effort(height_mm, gt):
    from scipy import ndimage
    obs = height_mm > -32768
    out = {"gt_lethal": int((gt == LETHAL).sum())}
    for k in PREFILLS:
        pre = prefill(height_mm, k)
        diff = obs & ((gt == LETHAL) != (pre == LETHAL))
        lab, n_reg = ndimage.label(diff, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        out["none" if k is None else f"{k} m"] = {
            "cells": int(diff.sum()), "regions": int(n_reg), "regions_5plus": int((sizes >= 5).sum()),
            "gt_lethal_missed": int(((gt == LETHAL) & (pre != LETHAL)).sum()),
            "extra_lethal": int(((pre == LETHAL) & (gt != LETHAL)).sum())}
    return out


def gt_labels(base, labels_onto_idx, gp):
    """Ground truth in the tool's label values: GT lethal = cost 254 of the grid built from the labels."""
    onehot = np.zeros((len(base), len(ONTOLOGY_IDS)), np.float32)
    onehot[np.arange(len(base)), labels_onto_idx] = 1.0
    g = build_grid(base, onehot, np.zeros(len(base), bool), gp, COST_LUT)
    return np.where(g.cost == 254, LETHAL, np.where(g.source_flags > 0, PASSABLE, 0)).astype(np.uint8)


def camera_entry(img_bgr, hfov_deg, yaw_deg, width=960):
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {"jpeg_b64": base64.b64encode(jpg.tobytes()).decode(), "hfov_deg": hfov_deg, "yaw_deg": yaw_deg}


def rellis_scans(seq, picks, gp, oracle):
    from ml.fusion.projection import load_rellis_calib
    insp = json.loads((REPO / "docs/measurements/bag_00001_inspection.json").read_text())
    T_bl = T_root_frame(tf_graph(insp["tf_static"]), insp["pointcloud"]["frame_id"])  # same mount in 00001, 00004
    cam, T_cl = load_rellis_calib(seq)
    axis = T_bl[:3, :3] @ T_cl[:3, :3].T @ np.array([0, 0, 1.0])  # camera optical axis in base_link
    hfov = float(np.degrees(2 * np.arctan(cam.width / (2 * cam.K[0, 0]))))
    yaw = float(np.degrees(np.arctan2(axis[1], axis[0])))
    images = image_frames(seq)
    for idx in picks:
        pts = np.fromfile(scan_paths(seq, idx)[0], np.float32).reshape(-1, 4)
        valid, base = base_points(pts[:, :3], T_bl)
        lay = layers(base, pts[valid, 3], gp)
        img = cv2.imread(str(images[idx][1])) if idx in images else None  # RELLIS images share the scan index
        entry = {"id": f"{seq}/{idx:06d}", "stamp": images[idx][0] if idx in images else None,
                 "points": int(len(base)), "camera": camera_entry(img, hfov, yaw)}
        gt = gt_labels(base, ONTO_LUT[load_scan_labels(seq, idx)[valid]], gp) if oracle else None
        yield entry, lay, gt


def decode_pointcloud2(msg):
    """Generic sensor_msgs/PointCloud2 -> (xyz (N,3) float, intensity (N,) or None)."""
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    fields = {f.name: f for f in msg.fields}
    dt = np.dtype({"names": [f.name for f in msg.fields], "formats": [types[f.datatype] for f in msg.fields],
                   "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    arr = np.frombuffer(bytes(msg.data), dt, count=msg.width * msg.height)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    xyz = np.where(np.isfinite(xyz), xyz, 0.0)
    inten = next((arr[k].astype(np.float64) for k in ("intensity", "reflectivity", "remission") if k in fields), None)
    return xyz, inten


def decode_image(msg, msgtype):
    if msgtype.endswith("CompressedImage"):
        return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        img = raw[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1] if enc == "rgb8" else img
    if enc == "mono8":
        return cv2.cvtColor(raw[:, :msg.width], cv2.COLOR_GRAY2BGR)
    if enc.startswith("bayer_"):
        code = {"bayer_rggb8": cv2.COLOR_BayerBG2BGR, "bayer_bggr8": cv2.COLOR_BayerRG2BGR,
                "bayer_gbrg8": cv2.COLOR_BayerGR2BGR, "bayer_grbg8": cv2.COLOR_BayerGB2BGR}[enc]  # OpenCV names row 2
        return cv2.cvtColor(raw[:, :msg.width], code)
    return None


def bag_scans(bag, cloud_topic, image_topic, n_pick, T_bl, hfov, yaw, gp):
    from rosbags.highlevel import AnyReader
    with AnyReader([Path(bag)]) as r:
        clouds = [c for c in r.connections if c.topic == cloud_topic]
        assert clouds, f"{cloud_topic} not in {bag}: {sorted({c.topic for c in r.connections})}"
        stamps = [t for _, t, _ in r.messages(connections=clouds)]
        picks = set(np.unique(np.linspace(0, len(stamps) - 1, n_pick).round().astype(int)).tolist())
        want = {stamps[i] for i in picks}
        imgs = [c for c in r.connections if c.topic == image_topic] if image_topic else []
        img_t = [t for _, t, _ in r.messages(connections=imgs)] if imgs else []
        near = {t: img_t[int(np.argmin(np.abs(np.asarray(img_t) - t)))] for t in want} if img_t else {}
        frames = {}
        for c, t, raw in r.messages(connections=imgs):
            if t in near.values():
                frames[t] = decode_image(r.deserialize(raw, c.msgtype), c.msgtype)
        for c, t, raw in r.messages(connections=clouds):
            if t not in want:
                continue
            msg = r.deserialize(raw, c.msgtype)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9  # measurement time, not log time
            xyz, inten = decode_pointcloud2(msg)
            valid, base = base_points(xyz, T_bl)
            rem = inten[valid] / max(float(np.percentile(inten[valid], 99)), 1e-9) if inten is not None else np.zeros(len(base))
            lay = layers(base, rem, gp)
            img = frames.get(near.get(t))
            yield ({"id": f"t{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}", "stamp": stamp, "points": int(len(base)),
                    "camera": camera_entry(img, hfov, yaw) if img is not None and hfov else None}, lay, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rellis", help="RELLIS-3D sequence, e.g. 00001")
    ap.add_argument("--scans", help="RELLIS scan range a:b (end exclusive)")
    ap.add_argument("--bag")
    ap.add_argument("--cloud-topic")
    ap.add_argument("--image-topic")
    ap.add_argument("--lidar-to-base", default="0,0,0,0,0,0", help="x,y,z,roll,pitch,yaw (m, deg): base_link <- lidar")
    ap.add_argument("--camera-hfov", type=float, help="camera horizontal field of view (deg), to draw it on the grid")
    ap.add_argument("--camera-yaw", type=float, default=0.0, help="camera heading in base_link (deg, + = left)")
    ap.add_argument("--pick", type=int, default=50, help="number of scans, spread evenly over the range")
    ap.add_argument("--oracle-labels", help="RELLIS only: also write the ground truth as a labels file")
    ap.add_argument("--effort-out", help="with --oracle-labels: cells and regions to correct per prefill height (json)")
    ap.add_argument("--id", help="bundle id (default: from the source)")
    args = ap.parse_args()
    gp = GridParams()
    if args.rellis:
        lo, hi = (int(v) for v in args.scans.split(":"))
        picks = np.unique(np.linspace(lo, hi - 1, args.pick).round().astype(int)).tolist()
        gen = rellis_scans(args.rellis, picks, gp, bool(args.oracle_labels))
        source = {"rellis": args.rellis, "scans": args.scans}
        bundle_id = args.id or f"rellis_{args.rellis}_{lo}-{hi}_pick{args.pick}"
    else:
        x, y, z, roll, pitch, yaw = (float(v) for v in args.lidar_to_base.split(","))
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
        gen = bag_scans(args.bag, args.cloud_topic, args.image_topic, args.pick, make_T(R, np.array([x, y, z])),
                        args.camera_hfov, args.camera_yaw, gp)
        source = {"bag": str(args.bag), "cloud_topic": args.cloud_topic, "image_topic": args.image_topic,
                  "lidar_to_base": args.lidar_to_base}
        bundle_id = args.id or f"bag_{Path(args.bag).name}_pick{args.pick}"
    scans, oracle, effort = [], {}, []
    for entry, lay, gt in gen:
        entry["layers"] = {"height_mm": b64(to_screen(lay["height_mm"]), "<i2"), "count": b64(to_screen(lay["count"]), "<u2"),
                           "remission": b64(to_screen(lay["remission"]), "u1")}
        scans.append(entry)
        if gt is not None:
            oracle[entry["id"]] = {"labels": b64(to_screen(gt), "u1"), "reviewed": True, "seconds": 0}
            effort.append(correction_effort(lay["height_mm"], gt))
        print(entry["id"], entry["points"], "points", "camera" if entry["camera"] else "no camera")
    bundle = {"format": "bev-bundle/1", "id": bundle_id, "created": datetime.date.today().isoformat(), "source": source,
              "grid": {"n": gp.n, "resolution_m": gp.resolution_m, "extent_m": gp.extent_m,
                       "obstacle_height_m": gp.obstacle_height_m,
                       "orientation": "row 0 = +x (forward) edge, col 0 = +y (left) edge; base_link at the centre"},
              "label_values": {"0": "unlabelled", "1": "passable", "2": "lethal", "3": "unsure"},
              "ego_box_m": {"x": [-0.9, 0.9], "y": [-0.8, 0.8]}, "scans": scans}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(bundle))
    print(f"{len(scans)} scans -> {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")
    if args.oracle_labels:
        Path(args.oracle_labels).write_text(json.dumps({"format": "bev-labels/1", "bundle": bundle_id,
                                                        "labeller": "ground truth (RELLIS-3D labels)", "scans": oracle}))
        if args.effort_out:
            out = {"date": datetime.date.today().isoformat(), "bundle": bundle_id, "scans": len(effort),
                   "gt_lethal_cells_per_scan_median": float(np.median([e["gt_lethal"] for e in effort])),
                   "definition": "cells the labeller must change from the prefill to reach the RELLIS-3D ground truth "
                                 "(lethal vs not, observed cells); regions = 8-connected groups of such cells, closer to "
                                 "the number of brush strokes or fills",
                   "by_prefill": {}}
            for k in PREFILLS:
                key = "none" if k is None else f"{k} m"
                col = lambda f: [e[key][f] for e in effort]
                out["by_prefill"][key] = {f"{f}_per_scan_median": float(np.median(col(f))) for f in
                                          ("cells", "regions", "regions_5plus", "gt_lethal_missed", "extra_lethal")}
            Path(args.effort_out).write_text(json.dumps(out, indent=2) + "\n")
            print(json.dumps(out["by_prefill"], indent=1))


if __name__ == "__main__":
    main()
