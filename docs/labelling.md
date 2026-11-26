# Labelling lethal cells on the BEV grid

Measuring the safety loss on new data (a new site, our own robot, a degraded sensor) needs ground truth: which
cells of the 40 m × 40 m, 0.2 m grid are truly lethal. Labelling every lidar point is slow. Instead, a labeller
paints cells directly on the grid the pipeline builds, so a labelled scan gives the loss directly: the share of
lethal cells the pipeline reports free (cost < 50).

## Workflow
1. **Export a bundle** on the server (`pipeline/bev_label_export.py`):
   ```bash
   # our own robot or sensor: any ROS 2 bag with a PointCloud2 topic
   python -m pipeline.bev_label_export --bag <bag dir> --cloud-topic <topic> --pick 50 \
       --lidar-to-base x,y,z,roll,pitch,yaw [--image-topic <topic> --camera-hfov <deg> --camera-yaw <deg>] \
       --out <data root>/labels/<name>/bundle.json
   # RELLIS-3D scans (with the ground truth, to check a labeller or the tool)
   python -m pipeline.bev_label_export --rellis 00001 --scans 0:1047 --pick 10 \
       --out <dir>/bundle.json --oracle-labels <dir>/labels_gt.json
   ```
   `--pick` spreads the scans evenly over the drive. Labels spread across a drive are what calibrates a new site;
   the first scans of a drive are not (`docs/measurements/goose_sites.json`).
2. **Label** in `tools/bev_labeler.html`, a single file that runs in any browser with no server. Download it and the
   bundle (VS Code: right-click → Download), open the HTML file, then *Load bundle*. Forward is up and the machine
   is the white box at the centre. Paint with the brush, fill a region, or draw a box. Press *Enter* to mark a scan
   reviewed and go to the next one. *Save labels* writes `labels_<bundle>_<name>.json`. The browser also autosaves;
   *Load labels* resumes from a saved file.
3. **Read the labels** back on the server (`pipeline/bev_labels.py`): `summary` gives progress and time per scan,
   `compare` gives agreement with a reference, and `loss()` gives a predicted grid's safety loss.

## Rules (also shown in the tool)
- **Lethal:** the machine must not enter. Trees, poles, posts, rocks, logs and objects taller than about 30 cm,
  buildings, fences, barriers, vehicles, people, deep water, drop-offs.
- **Passable:** dirt, gravel, asphalt, concrete, grass (even tall), bushes, mud, puddles, rubble. These are costly
  but not lethal in `config/class_costs.yaml`, which is what the RELLIS-3D ground truth follows.
- **Unsure:** cannot tell from the points and the image. Left out of the loss.
- **Purple cells** have points only more than 2.5 m above the ground, usually tree canopy. The cost table and the
  RELLIS-3D ground truth count canopy as lethal, so they are prefilled lethal.

## The prefill, and why it never comes from the model
The tool starts each scan from a height rule: lethal above a height the labeller picks, default 1.0 m, or none.
Every other observed cell starts passable. The prefill never comes from the model being evaluated: correcting the
model's output would hide exactly the misses the loss is meant to count.

On 50 RELLIS-3D test scans, against the ground truth (`docs/measurements/bev_label_prefill_00001.json`), per scan
(median):

| Prefill: lethal above | Cells to change | Regions to fix | Regions of 5+ cells |
|---|---|---|---|
| 0.3 m (the pipeline's step height) | 3,720 | 441 | 79 |
| 1.0 m (default) | 534 | 148 | 24 |
| none (paint every lethal object) | 1,360 | 59 | 15 |

A 0.3 m rule marks tall grass and bushes lethal, so it costs the most work. Left unchanged, the 1.0 m prefill
already finds 73 % of the truly lethal cells, at 81 % precision.

## Check a labeller before trusting their labels
Before labelling new data, label `<data root>/labels/rellis_00001_check10/bundle.json` (10 RELLIS-3D test scans).
Then compare with the ground truth:
```bash
python -m pipeline.bev_labels compare --labels labels_rellis_00001_check10_<name>.json \
    --reference <data root>/labels/rellis_00001_check10/labels_gt.json
```
This gives the labeller's recall and precision on lethal cells against the ground truth. Still to add: how far their
labels move the measured loss, which needs the pipeline's grids for the same scans saved by a replay.

## Tests
`node tools/test_bev_labeler.mjs` runs unit tests of the tool's core. With a bundle, its ground truth and the effort
file as arguments, it also checks that the tool's prefill matches the exporter on every scan, and writes a labels
file that `pipeline/bev_labels.py` must read back.
