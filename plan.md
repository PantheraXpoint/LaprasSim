# LaprasSim — Simulation Plan

## Goal

Build an Isaac Sim simulation of the existing smart room in which a human moves
through a **fixed, scripted sequence** of actions (enter → interact → exit) while
an **RTX Radar** logs its returns. The rendered view streams to the browser over
the existing WebRTC layer. Radar output is written to disk in a **source-agnostic
frame format** so that real radar data (later, via MQTT) can reuse the same
downstream code to reconstruct the human path.

The legacy live-MQTT viewer (`start_3d_visualization_stream.py`) is retained as
legacy and is **not** a dependency of this work.

## Target platform

- **Isaac Sim 5.1 GA** (pin this version; the RTX Radar API changed across 4.5 → 5.0 → 6.0).
- Backend runs on GPU; rendered view streams to the browser (reuse `web-viewer-sample`).

## Build order (checkpoints)

Build strictly in order. Each checkpoint must pass its acceptance test before the next.

1. **Scene loads in Isaac Sim** ← current checkpoint (detailed below)
2. **Human moves through the fixed sequence** (IRA character + command file)
3. **Radar produces data** (RTX Radar + Motion BVH, visualized in viewport)
4. **Log to disk** (radar frames + ground-truth human pose, source-agnostic format)

---

## Checkpoint 1 — Scene loads cleanly in Isaac Sim 5.1

**Scope:** Get `smart_room.usda` opening in Isaac Sim with correct orientation,
physics colliders, and an interior camera. No human, no radar yet.

**Context — current converter state** (`xml_to_usd.py`):
- Sets the stage to **Y-up** (`SetStageUpAxis(..., .y)`) — needs to become Z-up.
- Writes **no colliders** on any geometry — needs static colliders.
- `build_floor_and_ceiling` emits only a floor, no ceiling — leave as-is (open view).
- `metersPerUnit = 1.0` — already correct for Isaac Sim, keep.

### Tasks

1. **Up-axis → Z-up.**
   In `xml_to_usd.py`, output Z-up so Isaac Sim, navmesh baking, and People assets
   get their expected convention. Prefer remapping coordinates natively
   (XML height → USD Z, XML depth → USD Y) over rotating the root prim, so
   character facing directions stay clean in Checkpoint 2. Keep `metersPerUnit = 1.0`.

2. **Colliders.**
   Add `UsdPhysics.CollisionAPI` to the floor and all wall segments as static
   colliders. Add a single `UsdPhysics.Scene`. This is what prevents a character
   or object from falling through in later checkpoints.

3. **Interior camera.**
   Add a default camera positioned inside the room, looking across it. Without
   this the scene shows only the exterior (white box).

4. **Radar placeholder (optional, cheap).**
   Emit one empty `/World/Radar` Xform at a chosen wall/corner mount position so
   Checkpoint 3 has a known attachment point. No sensor logic yet.

5. **Load path.**
   Provide the exact way to open the USD in Isaac Sim 5.1: GUI open, plus a
   headless `SimulationApp` load check. Do **not** wire the old kit-viewer path.

### Acceptance test

- Opens in Isaac Sim 5.1; room stands upright with Z-up.
- Interior is visible from the default camera.
- Floor and walls report colliders in the physics inspector.
- A headless load prints success with no errors.

### Out of scope for Checkpoint 1

- IRA character / command file (Checkpoint 2)
- RTX Radar + Motion BVH (Checkpoint 3)
- Disk logging + ground-truth pose (Checkpoint 4)
- Seat `walk_to_offset` / `interact_offset` child prims (added in Checkpoint 2 when Sit is wired)

---

## Forward-looking requirements (bake in early, don't build yet)

- **Log ground-truth pose with radar** (Checkpoint 4): every logged radar frame is
  paired with the character's true position/action that frame, so the paired
  dataset can train/validate path reconstruction later.
- **Source-agnostic radar frame schema**: define one format
  (timestamp, points, Doppler velocity, sensor pose) that both Isaac RTX Radar
  output and future real-sensor-over-MQTT data convert into, so reconstruction
  code is identical for sim and real.

## Known technical constraints

- **RTX Radar requires Motion BVH enabled** (`--/renderer/raytracingMotion/enabled=true …`
  or `SimulationApp({"enable_motion_bvh": True})`), or it produces no valid Doppler /
  no useful output. It is VRAM-heavy — acceptable for a short scripted demo.
- **RTX Radar is an approximation** (WPM/DMAT model); it captures system-level effects
  but does not match a specific physical sensor bit-for-bit. Expect a sim-to-real gap
  to close later with some real data.
- **People animation** uses `isaacsim.replicator.agent` (IRA), which supersedes
  `omni.anim.people`. Sit requires seat prims with `walk_to_offset` / `interact_offset`
  children, scaled to the sit animation.