# Checkpoint 3 — RTX Radar capture + paired dataset

Status: **implemented** (radar produces real point clouds paired per-frame with
ground truth, in MM-Fi format). **Known open item:** the Doppler channel (`d`)
currently reads 0 — see *Known limitations* below.

A wall-mounted RTX Radar targeting the TI **IWR6843** scans the room while the
Checkpoint-2 human runs the sequence. Each frame writes a radar point cloud
paired with the ground-truth pose + activity label; a batch of runs forms the
simulated radar↔motion dataset.

## Sensor setup (`run_checkpoint3.py`)

- **API:** `isaacsim.sensors.experimental.rtx` — `Radar`, `RadarSensor`,
  `parse_generic_model_output_data`; `enable_extension("isaacsim.sensors.rtx.nodes")`.
- **Motion BVH is mandatory** for radar Doppler:
  `SimulationApp({"enable_motion_bvh": True})`.
- **Placement:** right wall at 1.5 m, `/World/RadarSensor` at ≈(4.9, 3.0, 1.5),
  aimed **−X** into the room (side view). The sensor boresight is local **+X**,
  so aiming −X uses `orientations = [0,0,0,1]` (wxyz = 180° about Z). Verified
  empirically.
- **Capture:** a `Writer` with the `GenericModelOutput` annotator. **Critical
  gotcha:** the writer's `__init__` **must** set
  `self.data_structure = "renderProduct"`, otherwise `data["renderProducts"]` is
  absent and you silently get **0 detections**. Step the sim with `sim.update()`.
- GMO fields per point → MM-Fi columns: `x,y,z` (sensor frame, m),
  `rv_ms` → `d` (Doppler), `scalar` → `I` (intensity).

## IWR6843 parameterisation (matched vs gap)

The default RTX profile is a 77 GHz automotive radar. Settable attributes are
retuned toward the IWR6843 (60–64 GHz); the rest is documented as the sim-to-real
gap and written to **`radar_params.json`** each run (with a full attribute dump).

| Matched (set) | Value | Gap (not exposed / fixed) |
|---|---|---|
| carrier frequency | 62 GHz | 3TX/4RX MIMO virtual-array geometry (12 ch) |
| wavelength | ~4.84 mm | ISK antenna radiation pattern |
| max range | 12 m (indoor) | on-chip CFAR / DoA processing |
| azimuth FoV | ±60° | chirp-bandwidth → range-resolution coupling |
| elevation FoV | ±20° | (see GitHub disc. #373 for missing waveform params) |
| tick rate | 10 Hz | |

## MM-Fi output format

Each frame is an `N x 5` float32 `.bin`: `(x, y, z, d, I)`, right-handed, after
**0.5 s temporal aggregation** (MM-Fi targets ~128 pts/frame; ours is sparser).
The **true variable N** is stored — never padded/downsampled at write time
(that is a model-loader step). Point counts are logged per frame.

```
out/E01/S01/A01/
  radar/frameNNNNNN.bin   N x 5 float32 (x,y,z,d,I)  — per frame, 0.5 s aggregated
  radar/point_counts.csv  true N per frame
  radar_params.json       matched-vs-gap IWR6843 list + full attribute dump
  ground_truth.npz        Checkpoint-2 root pose + joints (same frames)
  action_segments.csv     MM-Fi frame-range labels
  meta.json               fps, sensor pose, aggregation window, taxonomy
  video.mp4               optional camera render (--no-mp4 to skip)
```

## Run it

```bash
/isaac-sim/python.sh /quang/omniverse/run_checkpoint3.py \
    --env E01 --subject S01 --action A01 --fps 24 --idle-sec 2
```
Args: `--agg-window` (radar aggregation seconds, default 0.5), `--no-mp4`, plus
all the Checkpoint-2 human/render args. For a batch, vary `--action`,
`--walk-speed`, `--idle-sec`, and the entry/path in `lapras_human.py`.

## Acceptance test (from plan2.md)

| Criterion | Status |
|---|---|
| Radar point clouds captured while the character runs the sequence | ✅ real returns, ~20 pts/frame after aggregation |
| Per-frame radar time-synced with ground truth (position, pose, label) | ✅ shared frame index + `ground_truth.npz` |
| MM-Fi `N x 5` `.bin`, variable N stored, 0.5 s aggregation | ✅ `radar/frameNNNNNN.bin` + `point_counts.csv` |
| Matched-vs-gap IWR6843 parameters written | ✅ `radar_params.json` |
| Points visibly track the character | ✅ point positions follow the trajectory |
| Radar honesty (approximate; document the gap) | ✅ 77 GHz→IWR6843 gap documented |

## Known limitations / next

- **Doppler = 0.** The per-frame `timeline.set_current_time()` stepping appears
  to rob the radar of the inter-frame motion it needs for Doppler. Fix: drive the
  timeline with natural playback (advance + read the current time) instead of
  jumping per frame, then re-verify `rv_ms`.
- **Point density** (~20/frame) is below MM-Fi's ~128; loosen CFAR / raise
  ray density / RCS tuning if a denser cloud is wanted.
- **Batch generation** (8–10 runs with entry/speed/path variation) is a loop over
  `run_checkpoint3.py`; not yet scripted.

> Requires an Isaac Sim 6.0 GPU host. Motion BVH is VRAM-heavy but fine on the
> 24 GB RTX 3090 for these scripted runs.
