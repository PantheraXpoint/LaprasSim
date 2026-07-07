# LaprasSim — simulated radar ↔ movement dataset (Isaac Sim 6.0)

Build an Isaac Sim simulation of the LAPRAS smart room in which a human moves
through a **fixed, scripted sequence** (enter → walk → sit → idle → stand →
exit) while a **wall-mounted RTX Radar** logs its returns. Simulation produces
paired **(radar point cloud, ground-truth motion)** data — in the **MM-Fi /
IWR6843** format — to develop and validate the reverse task: reconstructing a
human's path/trajectory in the room from real radar (later, over MQTT).

See [`plan.md`](plan.md) and [`plan2.md`](plan2.md) for the full design and the
dataset spec (taxonomy, MM-Fi format, sensor anchor).

## Checkpoints

| Doc | What | Status |
|---|---|---|
| [CHECKPOINT1.md](CHECKPOINT1.md) | Scene loads Z-up with colliders, camera, radar mount | ✅ |
| [CHECKPOINT2.md](CHECKPOINT2.md) | Human scripted sequence + MP4 + ground truth | ✅ |
| [CHECKPOINT3.md](CHECKPOINT3.md) | RTX Radar capture + paired MM-Fi dataset | ✅ (Doppler fix pending) |

---

## Prerequisites (host)

- Ubuntu host, NVIDIA driver ≥ 535 (tested 580.159), **Docker + NVIDIA Container
  Toolkit**, an **RTX GPU** (tested on RTX 3090, 24 GB — enough for Motion BVH).
- Internet access from the container: People characters, the motion library, and
  the radar profile stream from NVIDIA's cloud asset root on first use.
- An NVIDIA NGC account is not required for the public `isaac-sim` image, but you
  must accept the Omniverse EULA (env var below).

## Setup from scratch

### 1. Pull + run the Isaac Sim 6.0 container

Cache dirs are bind-mounted so the (slow) first cloud-asset/shader load is reused
across sessions. Adjust host paths (`/home/quang`, `~/docker/...`) to your box.

```bash
mkdir -p ~/docker/isaac-sim-6/{cache/kit,cache/ov,cache/pip,cache/glcache,cache/computecache,logs,data,documents}

docker run --name lapras_sim2 -it --entrypoint bash \
  --runtime=nvidia --gpus all \
  -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
  -e "NVIDIA_DRIVER_CAPABILITIES=all" -e "NVIDIA_VISIBLE_DEVICES=all" \
  --shm-size=8gb --network host -u 0:0 \
  -v ~/docker/isaac-sim-6/cache/kit:/isaac-sim/kit/cache:rw \
  -v ~/docker/isaac-sim-6/cache/ov:/root/.cache/ov:rw \
  -v ~/docker/isaac-sim-6/cache/pip:/root/.cache/pip:rw \
  -v ~/docker/isaac-sim-6/cache/glcache:/root/.cache/nvidia/GLCache:rw \
  -v ~/docker/isaac-sim-6/cache/computecache:/root/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim-6/logs:/root/.nvidia-omniverse/logs:rw \
  -v ~/docker/isaac-sim-6/data:/root/.local/share/ov/data:rw \
  -v ~/docker/isaac-sim-6/documents:/root/Documents:rw \
  -v /home/quang:/quang \
  nvcr.io/nvidia/isaac-sim:6.0.0
```

> `NVIDIA_DRIVER_CAPABILITIES=all` is required (the default `compute,utility`
> does not inject the Vulkan/GL libs the RTX renderer needs).

This repo lives at `/quang/omniverse` inside the container; Isaac Sim itself is
at `/isaac-sim` with its bundled Python `/isaac-sim/python.sh`.

### 2. Verify the GPU inside the container

```bash
nvidia-smi                       # must list the RTX GPU
/isaac-sim/python.sh -c "print('kit python ok')"
```

If `nvidia-smi` ever prints `Failed to initialize NVML: Unknown Error` /
`cudaErrorNoDevice`, the GPU has dropped from the container — restart it
(`docker restart lapras_sim2`); this is a host/driver issue, not the code.

### 3. First run caches the cloud assets

The first Checkpoint-2/3 run downloads the People motion library + character
(streamed from `get_assets_root_path()`), which is slow; subsequent runs hit the
bind-mounted cache and boot in ~30–60 s.

### Restart (subsequent sessions)

```bash
docker start -i lapras_sim2      # or: docker exec -it lapras_sim2 bash
cd /quang/omniverse
```

---

## Quickstart

```bash
cd /quang/omniverse

# 1. (re)generate the scene from XML — uses Kit's bundled OpenUSD (no venv/pip)
tools/run_converter.sh smart_room.xml smart_room.usda

# 2. Checkpoint 1 — headless load/acceptance check
/isaac-sim/python.sh load_scene_headless.py

# 3. Checkpoint 2 — human sequence + top-down MP4 + ground truth
/isaac-sim/python.sh run_checkpoint2.py --env E01 --subject S01 --action A01 --camera top

# 4. Checkpoint 3 — RTX radar + paired dataset (Motion BVH, needs the GPU)
/isaac-sim/python.sh run_checkpoint3.py --env E01 --subject S01 --action A01
```

Output for a run lands in `out/<Env>/<Subject>/<Action>/` (MM-Fi key):
`video.mp4`, `ground_truth.npz`, `action_segments.csv`, `radar/frameNNNNNN.bin`
(`N x 5` float32 `x,y,z,d,I`), `radar/point_counts.csv`, `radar_params.json`,
`meta.json`. See the checkpoint docs for arguments and the full format.

## Repository layout

```
xml_to_usd.py         smart_room.xml -> smart_room.usda (Z-up, colliders, camera, radar mount)
smart_room.xml        room/furniture/sensor definitions (source of truth)
smart_room.usda       generated scene (regenerable)
tools/run_converter.sh  run xml_to_usd.py with Kit's bundled OpenUSD (no pip install)

lapras_human.py       deterministic UsdSkel human drive (shared by CK2 & CK3)
lapras_dataset.py     source-agnostic MM-Fi dataset writer (radar .bin + ground truth)
run_checkpoint2.py    CK2 runner: human + MP4 + ground truth
run_checkpoint3.py    CK3 runner: + RTX radar, paired point clouds
load_scene_headless.py  CK1 headless load/acceptance smoke test

out/                  generated datasets & renders (gitignored, kept on disk)
```

## Notes

- `git` is not installed in the Isaac Sim container — commit from the host.
- The human is driven with **pure USD/UsdSkel** (deterministic, no navmesh /
  behaviour-agent) — see CHECKPOINT2.md for why the IRA People path was dropped.

## Legacy

The earlier browser/streaming viewer stack — `kit-app-template/` (Kit App
Streaming), `web-viewer-sample/` (WebRTC client), `old_lapras_viz/` (A-Frame +
MQTT), `scene/`, `summary.txt` — is retained on disk but **gitignored**. It is
superseded by this Isaac dataset pipeline and is not a dependency of the
checkpoints above. Its build/run instructions live in the git history of this
`README.md` (the "LAPRAS Omniverse Viewer" revision) if you need them.
