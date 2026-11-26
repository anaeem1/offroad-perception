# CLAUDE.md — Off-Road Perception Stack

## Why this project exists
Portfolio centerpiece for an application to a Perception Architecture lead role in construction
autonomy (deadline **Oct 30, 2026**). The role is about owning an *end-to-end perception system*:
sensors → perception → fusion → tracking → mapping → safety, with output contracts, decision
records, and risk assessments as deliverables. The portfolio gap this fills: no visible system-level,
multi-sensor, edge-deployed perception work with architecture artifacts.

**The value is in integration, measurement, and documentation, not model accuracy.**
A simple, well-measured, well-documented system beats a SOTA model with no contract.

## Scope guardrails (read before proposing work)
- Prefer off-the-shelf or lightly fine-tuned models. Do not start research detours.
- Every non-trivial design choice gets an ADR in `docs/adr/` (use `0000-template.md`).
- Every performance claim must be backed by a measurement committed to the repo.
- If a task threatens the weekly exit criterion, cut scope and record the cut in an ADR.
- Hard stop on new features after **Oct 26**; the remaining days are for polish and the write-up.

## Dataset: RELLIS-3D (Texas A&M, off-road, Clearpath Warthog)
- Sensors: Ouster OS1-64 lidar, Basler RGB camera, Nerian stereo, Velodyne, GPS, IMU.
- Labels: **semantic only** (per-point lidar, per-pixel camera). **No 3D boxes.** See ADR-0001.
- Raw sensor bags are **ROS 1**. Convert with `scripts/convert_bags.sh` (uses `rosbags`, no ROS 1 needed).
- Downloads are linked from github.com/unmannedlab/RELLIS-3D (mostly Google Drive; `gdown` may help).
  If a link fails, report it instead of guessing alternative sources.
- Needed: Ouster SemanticKITTI format + annotations, full images + annotations, calibration files,
  and at least one raw bag sequence for replay.

## Architecture (decided)
Camera semantic seg (SegFormer) + lidar semantic seg (range-image CNN, TensorRT-friendly)
→ late fusion (project lidar points into the camera image)
→ BEV traversability grid + clustering of non-traversable points
→ multi-object tracker (C++, Kalman filter + Hungarian)
→ outputs on the contract in `src/perception_msgs/`, plus a health monitor with degraded modes.

## Contract rules (do not violate)
- All outputs are in `base_link` (REP-103). `header.stamp` = lidar measurement time, not publish time.
- `cost == 255` is UNKNOWN and must never be treated as free.
- Obstacles are gated on `existence_probability`; COASTING tracks are predictions only.
- `MODE_SAFE_STOP` overrides all other outputs.
- Breaking changes to `perception_msgs` require a major version bump and an ADR.

## Environments
- **Server (this machine):** dataset storage, training, ONNX export, offline evaluation.
  - GPU / scheduler: SLURM, partition `H100` (4 nodes × 1 H100 NVL 94 GB, 32 CPU, 280 GB RAM; QoS
    `h100_normal`: ≤3 GPUs/user, ≤3 days). Submit with `scripts/slurm/*.sbatch` from the repo root.
    Nodes 1, 3 and 4 were down Oct 5–7 after an unexpected reboot; they were back by Oct 7.
  - **Compute nodes have no internet.** Download data, pip packages and HF weights on the login node
    (1 CPU). Jobs run with `HF_HUB_OFFLINE=1`.
  - Env: conda prefix at `<data root>/env` (no Docker/Apptainer access). Always `source env/activate.sh`.
    Pins in `env/requirements-server.txt`, full lock in `env/requirements-server.lock.txt`.
    torch stays on 2.5.x on purpose (TorchScript ONNX exporter, opset 16/17).
  - Data root: `/usace_share/Share_Abdullah/offroad_perception` (repo symlink `data`, gitignored).
    Shared NFS volume, 63 % used with 5.5 TB free (2026-10-31); this project uses ~200 GB incl. GOOSE. (`/home` was 99 % full until it was expanded to 10 TB ~Oct 18.)
- **Jetson (deployment target):** ROS 2 runtime, TensorRT engines, C++ nodes, latency measurement.
  - **Orin NX 8 GB** (not an Orin Nano, as first assumed), L4T R36.3.0 = **JetPack 6.0**, TensorRT 8.6.2,
    CUDA 12.2, **ROS 2 Humble already installed** (colcon present), Docker present. Power mode
    MAXN on Oct 17. The board also runs other people's work (Isaac ROS, nomad_node), so stop it before timing.
    **Internet since ~Oct 18** (it was offline before). Files still move by tarball (VS Code download →
    `~/parklabs/CAT` on the Jetson). A Claude Code session runs there: hand it self-contained prompts with
    a fixed reply format. Its clock was at 1970, so check NTP sync first, and run `conda deactivate`
    before any ROS 2 work. See `docs/jetson_setup.md`.
  - **Drops off Wi-Fi; only a physical restart (owner in the lab) brings it back.** Cause found 2026-11-04 from the
    journal: DHCP lost, then the WPA2-Enterprise login timed out 3x and NetworkManager gave up ('no-secrets') for
    good (its defaults). Fix proposed, not applied: `connection.auth-retries 0`, `autoconnect-retries 0`, optional
    reconnect timer (`docs/jetson_setup.md`). Board work goes in one unattended tmux script
    (`scripts/jetson/session.sh`) that restores the board on exit. Its `sudo -v` asks for the owner's password
    (sudoers `verifypw=all`), so the owner must be at hand to type it in tmux.
  - ONNX ships at **opset 17** (ADR-0006).
  - TensorRT engines must be built **on the Jetson**, not on the server.
  - Keep exported ONNX opsets compatible with the Jetson's TensorRT version.

## Timeline
| Week | Dates | Exit criterion |
|---|---|---|
| 1 | Oct 5–11 | Both seg models export to ONNX; lidar-on-camera projection overlay verified |
| 2 | Oct 12–18 → **Oct 18–21** | Fusion → BEV grid + tracking run on replayed bag; per-class IoU and ID-switch counts recorded |
| 3 | Oct 19–25 → **Oct 22–26** | C++/TensorRT nodes on Jetson; README latency table filled with measured numbers; planner consumes the contract |
| 4 | Oct 26–29 | ODD, hazard analysis/FMEA, ADRs complete; README reads as an architecture document; demo video |

**Re-plan (Oct 18):** week 2 started a week late. The owner chose **no scope cuts** and extra hours instead.
Week 2 is a Python reference pipeline on the server (also the golden reference for C++ parity tests);
week 3 is the C++/TensorRT runtime on the Jetson, including the C++ tracker, the planner consumer, and
bringing both models under budget. The Oct 26 feature stop is unchanged.

**Re-plan (Oct 24, ADR-0012):** owner decision: finish on the server first (robustness study, demo video,
README as an architecture document); the second Jetson run moves after the write-up. The deadline stands.

## Current state
*Updated 2026-11-26.*
- **Weeks 1–2 complete; week 3 per ADR-0012.** Held-out 00001 test: wedge mIoU 30.9 → 34.5 fused; lethal cells
  88.8 % lethal / 1.7 % free; MOTA 0.59, IDF1 0.56, 41 IDSW; contract-following planner (offline port,
  `pipeline/planner.py`) moves in 84 % of scans. C++ core = Python reference in all 9 stages.
- **Robustness study done** (`robustness_00001_test.json`, `docs/figures/robustness.png`, 18 runs via
  `scripts/slurm/robustness.sbatch`, faults in `pipeline/faults.py`): lidar faults raise lethal-reported-free
  1.67 % → 3.14 % (50 % returns lost) / 4.60 % (32 rings) while the planner moves as often and the health
  density floor (0.2) fires only at ≥ 75 % loss → hazard H-14 (RPN 60). Camera faults only remove the camera's
  in-view gain (4° drift: 34.5 → 30.9 = lidar-only); grid and tracking unchanged.
- **Demo:** `<data root>/videos/demo_00001_test.mp4` (105 s, 1080p, 33 MB; not in git), GIF + still in
  `docs/figures/`. Render data: `<data root>/runs/replay_00001_demo/render/`.
- **README rewritten** as the architecture document (at a glance, architecture, contract, results, robustness,
  safety case, deployment status, findings, decision log, limitations, reproduce).
- **Server env fix:** `env/activate.sh` puts cuDNN 9 on LD_LIBRARY_PATH; before Oct 24 every replay ran ORT on
  the CPU. Full test-block replay now ~5 min on GPU with `--default-only`.
- **Jetson run 2 (bundle 6, 2026-11-02, `jetson_replay_run2.txt`):** keeps up with 10 Hz (95 % of scans,
  queueing 4 ms, lidar path 80 ms/scan); grid age 228 ms median, **253 ms p95 vs 250 bound** (123 ms is bag sensor
  lag). INT8 engine slower than FP16 (64.7 vs 48.9 ms). **Health monitor defect** (also in run 1): density sampled
  every 64th point of a column-major cloud = beam 0 only (11 % vs 55 % valid), and best-effort QoS lost most
  6.3 MB clouds → lidar never OK, SAFE_STOP 386/436, H-6 dropout run inconclusive. Fixed in code 2026-11-03
  (all points; reliable depth 1 like segmentation_fusion), plus `onto_index` table and a `map_ms` column for the
  ~19 ms untimed class mapping.
- **Jetson runs 4-5 (bundle 7, 2026-11-03, `jetson_replay_run4.txt`), fix verified:** lidar OK after start-up,
  NOMINAL 374/434, planner moves in 79 % of decisions (offline 84 %); map_ms 12.3, lidar path 75 ms; grid age
  227 ms median, 15/303 grids (5.0 %) > 250 ms → 23 SAFE_STOP messages with both sensors OK (H-2 isolated).
  Dropout (H-6): FAILED 299 ms after the last scan, SAFE_STOP through the 3.1 s gap, OK on the next scan.
  Peak 53 °C / 19 W, no throttling. TensorRT warns "engine plan file across different models of devices" for
  the reused run-2 engines (timing unaffected). Pending: `replay_out7.tar.gz` (and `replay6_results.tar.gz`) to
  the server → `pipeline/compare_jetson_outputs.py` (grids vs Python reference), where the late grids fall, cmd_vel
  in the gap.
- **Live-driver QoS caveat:** the Ouster ROS 2 driver publishes best effort by default; a reliable subscription is
  incompatible with that. Replay (bag play, reliable) is fine; a live deployment must match the driver's QoS
  in both segmentation_fusion and health_monitor.
- **ADR-0005 accepted (2026-10-24):** output age ≤ 250 ms from the sweep-start stamp; contract v1.0,
  `perception_msgs` 1.0.0 (no message definition changed).
- **Public repo:** github.com/anaeem1/offroad-perception (pushed 2026-10-25). Push from this server with the
  repo-only deploy key `~/.ssh/offroad_perception_deploy` (set as `core.sshCommand` in the repo config):
  `git push`. Owner chose to publish everything as is (server paths, CLAUDE.md, author email).
- **Demo video public on YouTube (2026-11-01):** https://youtu.be/2L4K43ye_TA, linked from the README GIF and caption.
- **Next:** hardware details from the owner (lidars, robot) → record; owner labels the RELLIS check bundle;
  lidar-only RELLIS eval for the gate. Jetson: tarballs, Wi-Fi fix (board off Wi-Fi again ~2026-11-10).
- **Research track (after the application, owner request 2026-10-27):** paper on perception monitors that
  track safety, not inputs. Proposal doc: claude.ai/artifact/1oV5xPPsY1D9NJ66GhjBag. Pilot (`monitor_pilot_00001.json`,
  `pipeline/pilot_monitors.py`, 12 replays with PREFIX=pilot): at fault-free risk, lidar entropy keeps 58 % of
  scans, density 55 %, a learned combination (fault family held out) 40 %, oracle 84 %; deployed density floor
  lets 83 % through at 2.27 % (vs 1.67 %). Literature review done 2026-10-30
  (claude.ai/artifact/JxC4khugrRgoQptWNBT5C7): gate passes with conditions; closest work = Perceive With
  Confidence (arXiv 2403.08185, conformal, indoor) and Task-Aware Risk Estimation (RSS 2023, PAC, on-road);
  second dataset candidate GOOSE + GOOSE-Ex (check camera calibration and licence first).
  Report PDF: `CAT/offroad_perception_report.pdf` (doc claude.ai/artifact/PDUWaWWDs38zcMdgzZThVX).
  - **Conformal gate (2026-10-31, `conformal_gate_pilot.json`, `pipeline/conformal_gate.py`):** loss = per-scan
    lethal-reported-free share, 0 if rejected; alpha = fault-free mean 0.0198. Exchangeable 5 s block splits:
    risk ~alpha at 77-78 % coverage (oracle 90 %). Unseen fault family breaks it: fewer rings 1.9x alpha
    (density), range noise 1.7x (density/entropy at 100 % coverage); lost returns over-gated (26-40 %).
  - **GOOSE second benchmark (first results 2026-11-01, `goose_gate.json`, `pipeline/goose_gate.py`):**
    `scripts/download_goose.sh` (ownCloud mirrors, CC BY-SA 4.0) -> `<data root>/goose/3d/`;
    `config/goose_to_rellis.yaml` (64 -> RELLIS ids); recording-level split `config/goose_split.yaml` (GOOSE's own
    splits are by frame; test is unlabelled): 7 held-out recordings, 2,191 frames, incl. 4 rain/snow.
    SalsaNext trained on VLS-128 (`ml/lidar/train_salsanext.py`, 40 epochs, weights `<data root>/weights/salsanext_goose`,
    best frame-level val mIoU 33.4, `goose_salsanext_train_log.jsonl`). `pipeline/goose_monitor_eval.py`: single
    keyframes (no memory, tracking or camera); 10 runs via `scripts/slurm/goose_faults.sbatch`.
    Findings: clean per-scan loss 5.2 % (RELLIS 2 %); only lost returns raise it (75 %: 5.2 -> 9.3 %); fewer rings
    and blocked sectors lower it (lethal -> UNKNOWN). Density AUROC 0.77 on clean scans (tracks open scenes);
    lidar entropy 0.42 (best on RELLIS, 0.83, does not transfer). Loss varies by recording more than by weather
    (neubiberg rain 2.6 % < same-area overcast 4.7 %; campus rain 8-10 %). Leave-one-recording-out: risk > alpha
    on 5 of 7 recordings for every score, the oracle included; monitors reject the easiest recording (entropy keeps
    40 % of neubiberg rain) and accept the hardest. The pooled weather test passes only because neubiberg rain
    dominates it. Implication for the paper: marginal calibration fails under site shift; needs a shift-aware gate.
  - **Cross-fitted GOOSE study (done 2026-11-03, `goose_sites.json`, `pipeline/goose_sites.py`):** folds b, c in
    `config/goose_split.yaml`, all 23 recordings held out once; 7 models (`<data root>/weights/salsanext_goose_{a,b,c}_s0`
    + fold-a seeds 1-4; val mIoU 32.5-37.0; per-worker augmentation fix, so fold a s0 replaces the pilot model);
    runs `<data root>/runs/goose_heldout_{a,b,c}_<run>/` with MC dropout (8 passes), ensemble MI (fold a), in-grid
    entropy. alpha is a swept required level (0.05, 0.075): the faults lower the mean loss (mix 9.2 % < clean
    9.95 %), so the clean-mean alpha made every gate accept everything (first run, discarded).
    Clean loss per recording 2.5-21.8 %. AUROC (unsafe, clean): density 0.67, near coverage 0.59, MC-dropout MI 0.51,
    entropy 0.40, in-grid entropy 0.37; fold a ensemble MI 0.42 (density 0.82). alpha 5 %: exchangeable splits hold
    alpha for every gate; coverage oracle 90 %, learned 65 %, density 57 %, MC dropout 51 %, entropy 45-47 %.
    New recording (LORO): 7-10 of 23 above alpha for every gate, oracle 10/23 (ungated 19/23). Labelled scans from
    the new site, site-only calibration: 50 random scans -> 0.1-0.3 of 20 above alpha at 45-49 % coverage (oracle
    75 %); the first 50 of the drive -> 3-4 of 20 above (within-drive drift); adding site scans to the pool does not
    help (7-9 of 20). Fold a at 7.5 % is degenerate (mix 5.95 %).
  - **Conformal unit caveat:** `threshold(units=)` (2026-11-01) treats a scan's rows under all runs as one
    exchangeable unit. The RELLIS pilot (`conformal_gate_pilot.json`) used row-level units with 5 s block
    splits; with blocks as units (~10 per half) the 1/(n+1) term alone exceeds alpha, so its finite-sample
    guarantee is not valid as stated. Fix or reword before the paper.
  - **RELLIS calibration pool (2026-11-26, `rellis_calibration_pool.json`, `pipeline/rellis_calibration_pool.py`):**
    lidar model never trained on 00000 val+test (1,448), 00001 val+test (2,319; val 1047-2318 tuned the pipeline),
    00002 test (1,989) = 5,756 scans; 00003/00004 are all training. Raw bags here: 00001, 00004 only; official
    merged bags for 00000 (23 GB) and 00002 (28 GB) exist (RELLIS-3D README). Units = blocks assigned at random;
    no threshold exists unless 1/(n_cal+1) <= alpha: pilot pool (00001 test, 5 s) min alpha 0.091, so its 0.0198 was
    impossible; all held out lidar-only 0.0175 (5 s) / 0.0069 (2 s). Loss autocorr 0.07 at 3 s, density 0.92 at 5 s.
    Plan: lidar-only eval (scans + poses, like GOOSE) on all 5,756 held-out scans, alpha 0.05/0.075, plus a
    leave-one-sequence-out test. Not started.
  - **BEV labelling tool (2026-11-26, `docs/labelling.md`):** `pipeline/bev_label_export.py` (RELLIS scans or any
    ROS 2 bag -> bundle of height/count/remission layers + camera), `tools/bev_labeler.html` (browser, no server;
    brush/fill/box, prefill from height, autosave), `pipeline/bev_labels.py` (read, loss, compare). Tested:
    `node tools/test_bev_labeler.mjs` (JS prefill = Python on 50 scans), GT round trip exact. Prefill effort
    (`bev_label_prefill_00001.json`): 1.0 m default leaves 534 cells / 148 regions per scan; unchanged it finds 73 %
    of GT lethal at 81 % precision. Labeller check bundle: `<data root>/labels/rellis_00001_check10/`.
  - **Own hardware (owner, 2026-11-19):** the lab robot has a lidar, and the owner has a separate lidar. Plan:
    new-site drives (site commissioning for real) and real sensor faults (shield in front of the spare lidar).
    Waiting on: lidar models, robot platform/ROS version/odometry/TF/camera, sites, labelling time.
- Evaluation notes: RELLIS-3D splits are by sequence (00004 is all training data; use 00001); mIoU over
  "present" classes is dominated by tiny-support classes, so report the ≥10k-point mean alongside.

## Working conventions
- Python for training and evaluation; C++ for the runtime tracker and inference nodes.
- Small, reviewable commits with descriptive messages.
- Keep `docs/week1_checklist.md` (and later weekly checklists) updated as tasks complete.
- Measurements go in `docs/measurements/*.json`, written by the script that measured them.
  Quote numbers from there, never from memory.
- At the end of each session, update the "Current state" section above.
