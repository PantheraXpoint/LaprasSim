# LAPRAS Omniverse Viewer

Migration of the LAPRAS++ Smart Room 3D sensor visualization from A-Frame/Three.js to **NVIDIA Omniverse Kit App Streaming**.

The Kit application runs headless on an RTX server, renders with RTX ray tracing, and streams pixels over WebRTC to any Chromium-based browser (MacBook, etc.).

---

## Goals

1. **Visualization** — RTX-rendered smart-room scene driven by live MQTT sensor data
2. **Simulation** — leverage PhysX + USD for physics-accurate sensor/actor modeling
3. **Data curation** — use Omniverse Replicator to generate labeled synthetic datasets for activity recognition research

---

## Architecture

```
┌────────────────── Server (4× RTX 3090) ──────────────────┐
│                                                          │
│  MQTT broker ──► Existing Python service                 │
│                  (flatten + /api/latest + RAG/captions)  │
│                              ▲                           │
│                              │ HTTP (localhost)          │
│                  ┌───────────┴─────────────────┐         │
│                  │  Kit App (headless, GPU 0)  │         │
│                  │  - smart_room.usda          │         │
│                  │  - lapras.setup ext         │         │
│                  │  - lapras.messaging ext     │         │
│                  │  - WebRTC streaming         │         │
│                  └───────────┬─────────────────┘         │
│                              │ WebRTC (49100 / 47998)    │
│                  ┌───────────┴─────────────────┐         │
│                  │  web-viewer-sample (Vite)   │         │
│                  │  port 5173                  │         │
│                  └───────────┬─────────────────┘         │
└──────────────────────────────┼───────────────────────────┘
                               │
                               ▼
                       MacBook browser
```

---

## Prerequisites

- **Server**: Ubuntu 22.04 host, NVIDIA driver ≥ 535 (tested with 580.159), Docker + NVIDIA Container Toolkit, at least one RTX GPU
- **Client**: Chromium-based browser (Chrome / Edge / Brave)
- **Network**: server reachable from client on ports `5173`, `49100`, `47998` (use Tailscale if behind NAT)

---

## Setup

### 1. Start container with graphics capabilities

```bash
docker run -it --name omniverse \
  --gpus all --runtime=nvidia \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e NVIDIA_VISIBLE_DEVICES=all \
  --shm-size=8gb \
  -v /home/quang:/quang -v /ssd0:/ssd0 -v /ssd1:/ssd1 -v /ssd2:/ssd2 -v /ssd3:/ssd3 \
  -w /quang --network host -u 0:0 \
  nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
```

> **Critical**: `NVIDIA_DRIVER_CAPABILITIES=all` is required (default `compute,utility` does not inject Vulkan/GL libs).

### 2. Install system dependencies (inside container)

```bash
apt update
apt install -y curl git iproute2 \
    libgl1 libglu1-mesa libxt6 libsm6 libxext6 libxrender1 \
    libxrandr2 libxinerama1 libxcursor1 libxi6 libxxf86vm1 \
    libglib2.0-0 zenity vulkan-tools mesa-vulkan-drivers
```

### 3. Verify Vulkan + GPUs

```bash
ls /usr/share/vulkan/icd.d/ | grep nvidia    # must show nvidia_icd.*.json
vulkaninfo --summary 2>&1 | grep deviceName  # must list RTX 3090s
nvidia-smi
```

### 4. Create the Kit app from template

```bash
cd /quang
git clone https://github.com/NVIDIA-Omniverse/kit-app-template.git
cd kit-app-template
./repo.sh template new
```

| Prompt | Value |
|---|---|
| Accept terms | Yes |
| Create | Application |
| Template | USD Viewer |
| .kit file name | `lapras.viewer` |
| display name | `Lapras Viewer` |
| version | `0.1.0` |
| Setup extension name | `lapras.setup` |
| Setup display name | `Lapras Setup` |
| Messaging extension name | `lapras.messaging` |
| Messaging display name | `LAPRAS Messaging` |
| Add application layers | Yes |
| Layer selected | `[omni_default_streaming]: Omniverse Kit App Streaming (Default)` |

### 5. Convert smart_room.xml to USD

```bash
pip install usd-core    # or: pip install usd-core --user
python3 xml_to_usd.py smart_room.xml smart_room.usda
mkdir -p kit-app-template/source/extensions/lapras.setup/data
cp smart_room.usda kit-app-template/source/extensions/lapras.setup/data/
```

The converter writes all sensor binding metadata (`sourceKey`, `bindingType`, `thresholdSourceKey`, `attrKey`, `activityKey`, etc.) as USD custom attributes prefixed with `lapras:` — the runtime extension reads these directly without re-parsing XML.

### 6. Wire the USD as the default scene

In `source/apps/lapras.viewer.kit`, replace the `content.emptyStageOnStart` line with:

```toml
content.emptyStageOnStart = false
auto_load_usd = "${lapras.setup}/data/smart_room.usda"
```

### 7. Remove the sample USD extension

The default `omni.usd_viewer.samples` overrides the custom scene. Remove it from both kit files:

```bash
sed -i '/"omni.usd_viewer.samples" = {}/d' source/apps/lapras.viewer.kit
sed -i '/"omni.usd_viewer.samples-106.3.3",/d' source/apps/lapras.viewer_streaming.kit
```

### 8. Build

```bash
./repo.sh build
```

### 9. Clone the web viewer client

```bash
cd /quang
git clone https://github.com/NVIDIA-Omniverse/web-viewer-sample.git
cd web-viewer-sample
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt install -y nodejs
npm install
```

### 10. Configure the web client

```bash
HOST_IP=$(hostname -I | awk '{print $1}')
sed -i "s/\"server\": \"127.0.0.1\"/\"server\": \"$HOST_IP\"/" stream.config.json
```

---

## Running

Two terminals required.

### Terminal 1 — Kit streaming app

```bash
docker exec -it omniverse bash
cd /quang/kit-app-template
CUDA_VISIBLE_DEVICES=0 ./repo.sh launch -- --no-window --allow-root
```

Pick `lapras.viewer_streaming.kit`. Wait for:

```
[Info] [omni.kit.livestream.app.plugin] Started primary stream server on signal port 49100 and stream port 47998
... app ready
```

Verify the smart_room USD opened:

```bash
LOG=$(ls -t /root/.nvidia-omniverse/logs/Kit/Lapras*Streaming/0.1/kit_*.log | head -1)
grep smart_room "$LOG"
# expected: "/.../smart_room.usda opened successfully"
```

### Terminal 2 — Web viewer client

```bash
docker exec -it omniverse bash
cd /quang/web-viewer-sample
npm run dev -- --host 0.0.0.0
```

### Client (MacBook)

Open in a Chromium browser: `http://<server-ip>:5173`

Pick **"UI for any streaming app"** → **Next**.

> The "UI for default streaming USD Viewer app" option expects the bundled sample stages (`stage01.usd` etc.) and will fail with `Failed to open .../samples/stage01.usd` against a custom scene. Use the "any" variant for custom USDs.

---

## Restart (subsequent sessions)

```bash
docker start -i omniverse

# Terminal 1:
docker exec -it omniverse bash
cd /quang/kit-app-template && CUDA_VISIBLE_DEVICES=0 ./repo.sh launch -- --no-window --allow-root

# Terminal 2:
docker exec -it omniverse bash
cd /quang/web-viewer-sample && npm run dev -- --host 0.0.0.0
```

---

## Project structure

```
/quang/
├── omniverse/
│   ├── xml_to_usd.py                          # XML → USD converter
│   ├── smart_room.xml                         # source room definition
│   └── smart_room.usda                        # generated USD scene
├── kit-app-template/
│   ├── source/
│   │   ├── apps/
│   │   │   ├── lapras.viewer.kit              # base app (auto_load_usd set here)
│   │   │   └── lapras.viewer_streaming.kit    # streaming variant
│   │   └── extensions/
│   │       ├── lapras.setup/
│   │       │   ├── data/smart_room.usda       # scene loaded on startup
│   │       │   └── lapras/setup/setup.py
│   │       └── lapras.messaging/              # browser ↔ Kit message bridge
│   └── _build/linux-x86_64/release/           # build output
└── web-viewer-sample/
    └── stream.config.json                     # client-side server IP/ports
```

Logs: `/root/.nvidia-omniverse/logs/Kit/Lapras Viewer Streaming/0.1/`

---

## Ports

| Port | Purpose |
|---|---|
| 49100 | WebRTC signaling |
| 47998 | WebRTC media stream |
| 5173 | Web viewer UI (Vite dev server) |

---

## GPU assignment

| GPU | Role |
|---|---|
| 0 | Kit rendering (`CUDA_VISIBLE_DEVICES=0`) |
| 1–3 | Existing caption / embedding / RAG models |

---

## USD scene contents (smart_room.usda)

Generated from `smart_room.xml`:
- `/World/Room/Floor`, `/World/Room/Ceiling`
- `/World/Room/Walls/{back,left,right,front}` — walls split into segments around window/door openings
- `/World/Furniture/{tv_*, ac_*, table_*, chair_*}` — boxes for TV/AC/table, simple seat+back chairs
- `/World/Sensors/{dist,ir,light,temp,mot}_*` — small spheres with binding metadata as custom attributes
- `/World/Lights/{Dome, Sun}` — ambient dome + directional sun

Custom attributes preserved per prim:
- Sensors: `lapras:sourceKey`, `lapras:bindingType`, `lapras:thresholdSourceKey`, `lapras:thresholdValue`, `lapras:minValue`, `lapras:maxValue`, `lapras:activeValues`, `lapras:missingPolicy`, `lapras:label`, `lapras:kind`, `lapras:id`
- Chairs: `lapras:activityKey`
- ACs: `lapras:id` (for deriving `tilt_ac_N` keys)
- Root `/World`: `lapras:streamEndpoint`, `lapras:pollIntervalMs`, `lapras:samplePayload`

---

## Roadmap

1. ~~**`xml_to_usd.py`**~~ ✅ done
2. **Camera / scene polish** — adjust default camera to sit inside the room; optionally drop ceiling so view-from-above is unobstructed
3. **`lapras.stream` extension** — poll existing `/api/latest`, walk sensor prims, apply colour / emissive logic (port of `updateSensors / updateChairs / updateACs` from the A-Frame JS)
4. **`lapras.messaging` integration** — forward control button presses from the web UI back to `/api/control/command`
5. **Replicator pipeline** — randomized scenes for synthetic data generation (activity labels, sensor ground-truth)

---

## Troubleshooting

**`libGL.so.1: cannot open shared object file`** — container started without `NVIDIA_DRIVER_CAPABILITIES=all`. Recreate the container with that env var.

**`Vulkan 1.1 is not supported`** — same root cause as above, or NVIDIA Vulkan ICD missing. Confirm `ls /usr/share/vulkan/icd.d/ | grep nvidia` returns a file.

**`Invalid cross-device link` when `apt install`-ing nvidia packages** — do not install NVIDIA driver packages inside the container; they should be injected by the NVIDIA Container Toolkit. Fix by restarting the container with proper capabilities.

**`No such file or directory: kit/kit`** — `_build/` was wiped or didn't persist. Re-run `./repo.sh build`.

**`Omniverse Kit cannot be run as the root user`** — add `--allow-root` to the launch command.

**`NVST_R_BUSY` errors** — a previous browser session is still holding the stream. Close all tabs to the viewer, then refresh exactly one. If errors persist, Ctrl+C the Kit process and relaunch.

**`Failed to open .../samples/stage01.usd`** — you picked "UI for default streaming USD Viewer app" but loaded a custom scene. Switch to "UI for any streaming app".

**Sample scene loads instead of smart_room** — `omni.usd_viewer.samples` is still listed in one of the `.kit` files. Remove its line and rebuild (see Setup §7).

**Browser cannot connect** — confirm `ss -tlnp | grep -E "49100|47998|5173"` shows listeners on the server, and that `stream.config.json` `local.server` matches the IP the MacBook uses.

**Can only see exterior of the room (white box)** — camera is outside the closed-box room. Either orbit/zoom in with the mouse, drop the ceiling in `xml_to_usd.py`, or add a default interior camera in the setup extension.

---

## References

- [kit-app-template](https://github.com/NVIDIA-Omniverse/kit-app-template)
- [web-viewer-sample](https://github.com/NVIDIA-Omniverse/web-viewer-sample)
- [Omniverse Kit App Streaming docs](https://docs.omniverse.nvidia.com/kit/docs/kit-app-template/latest/docs/streaming.html)
- [Omniverse Replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html)
- [OpenUSD Python API](https://openusd.org/release/api/index.html)
