# LaprasSim — Dataset Design + Checkpoints 2 & 3 (rev. 2)

## Engine / environment (locked)

- **Isaac Sim 6.0.0 GA**, container `nvcr.io/nvidia/isaac-sim:6.0.0`
  (container name `lapras_sim2`, its **own** `~/docker/isaac-sim-6/cache/*`
  mounts — separate from the 5.1 container).
- Container root `/isaac-sim`; repo mounted at `/quang/omniverse`.
- Bundled Python `/isaac-sim/python.sh`. Converter (`xml_to_usd.py`) runs in an
  isolated `usd-core` venv (do NOT pip-install usd-core into Kit's Python).
- Checkpoint 1 PASSES on 6.0: Z-up, metersPerUnit=1.0, `/World/PhysicsScene`,
  floor + 9 wall colliders (glass excluded), `/World/Camera`, `/World/Radar`
  placeholder. Radar + people stacks present (`isaacsim.sensors.experimental.rtx`,
  `isaacsim.replicator.agent.schema`).

## Deliverable (the real goal)

Build a **simulated radar↔movement dataset** and, from it, do the **reverse task**:
given real radar data (later, over MQTT from the physical sensor), **reconstruct
the human's path/trajectory in the room**. Simulation produces paired
(radar, ground-truth motion) data to develop and validate that reconstruction
before/with real hardware.

Priority of inferred targets: **path/trajectory (primary)**, activity class
(secondary/metadata), pose/skeleton (supported by logging now, modeled later),
presence/counting (via multi-person later).

## Reference anchor (locked): MM-Fi + IWR6843

- **Physical sensor owned: TI IWR6843** (60–64 GHz FMCW, 3 TX / 4 RX → 12 virtual
  channels, ISK antenna ~7 dBi, broadly ±60° azimuth FoV, point cloud after
  on-chip CFAR + DoA, ~10–30 Hz).
- **Anchor dataset: MM-Fi**, because it uses the **IWR6843** — the same chip you
  own — and provides dense per-frame 4D pose ground truth (best for trajectory /
  pose work). MiliPoint (IWR1843, 77 GHz) is set aside: different sensor, not owned.
- **Labels:** keep the room-activity taxonomy as **metadata**, anchor the
  **spatial format + sensor config** to MM-Fi / IWR6843.

## Activity taxonomy (per-frame metadata labels)

`enter`, `walk`, `sit`, `sit_to_stand` (transition), `idle` (sit-still), `exit`.
Transitions carry strong Doppler; `idle` is near-zero Doppler — deliberately
spanning easy/hard extremes.

## Sensor configuration (locked)

- **One** RTX Radar, **wall-mounted at 1.5 m**, aimed horizontally (side view —
  matches real indoor monitoring). Placed on the wall with the longest clear
  sightline over walk-path + chair; **Claude Code selects from `smart_room.xml`
  geometry and reports the wall** (user may veto).
- Relocates the Checkpoint-1 `/World/Radar` placeholder from the ceiling corner to
  a wall at mid-height, horizontal aim.
- Default tick rate **~10 Hz**.
- **RTX Radar honesty:** the DMAT model is designed to be parameterized from an OEM
  spec sheet (so target the IWR6843 datasheet numbers), BUT current releases do
  **not** expose every documented waveform parameter (see GitHub disc. #373 /
  NVIDIA forum "Missing features of RTX Radar in Isaac Sim 5.0"). So the sensor
  match is **approximate**: set what's settable, document the rest as the
  sim-to-real gap, close it later with domain adaptation.

## MM-Fi data format (authoritative — match this exactly)

From the MM-Fi paper, the IWR6843 mmWave point cloud stores each point as
**5 float32 values: (x, y, z, d, I)** — x,y,z in metres, **d = Doppler**,
**I = signal intensity**. A `.bin` frame is a flat `N x 5` float32 array
(N points that frame).

- **Aggregation:** raw IWR6843 frames are sparse / sometimes empty, so MM-Fi
  aggregates each frame with adjacent frames over a **~0.5 s window to reach
  ~128 points/frame** (this is the `filtered_mmwave` variant). Our writer applies
  the same 0.5 s aggregation so sim output is MM-Fi-comparable.
- **Point count varies:** ~128 is the aggregation *target*, not exact. Frames
  naturally have variable N (fewer when far/idle, more when close/moving,
  near-zero possible). Store the true N; normalize to a fixed size only in
  the model's data loader.
- **Coordinates:** MM-Fi unifies point clouds under the **right-hand rule**;
  emit radar points right-handed and document radar axes vs the room's Z-up.
- **Directory key:** MM-Fi indexes samples as **Environment / Subject(Student) /
  Action** (e.g. E01/S01/A01). Our runs mirror this 3-level key.
- **Labels = frame-range segments.** MM-Fi's `action_segments.csv` stores
  `Environment, Student, Action, Segments`, where `Segments` is a list of
  `start-end` frame ranges. We emit our labels the same way — one segment per
  activity in a run, e.g.
  `enter:1-40; walk:41-120; sit:121-150; idle:151-250; sit_to_stand:251-280; exit:281-360`
  (multi-class within a run, vs MM-Fi's repetitions of one class — same structure).

## Per-frame ground truth (paired with radar point cloud)

Alongside the `N x 5` radar `.bin`, log per frame: `timestamp`, character root
`position` + `orientation`, `joint_positions` (pose), `sensor_pose`; plus the
run-level frame-range **segment labels** above. All in a **source-agnostic
schema** matching MM-Fi's layout, so real IWR6843-over-MQTT data reuses the same
pipeline/labels for reconstruction.

---

## Checkpoint 2 — Human + scripted sequence + MP4 (no radar yet)

**Scope:** one IRA/People character runs the fixed room-activity sequence; render
`/World/Camera` to a downloadable MP4; log ground-truth motion (position + pose
per frame) even before radar exists — this is the reconstruction target.

### Tasks
1. **Seat prep in `xml_to_usd.py`:** target chair gets `walk_to_offset` +
   `interact_offset` child prims, sized/oriented for the sit animation.
2. **Character + command sequence** (6.0 `isaacsim.replicator.agent`): spawn
   outside → enter → walk across the (future) radar view → walk to chair → sit →
   idle → stand → walk back → exit → despawn. Bake navmesh (route around walls).
3. **Headless run + timeline:** standalone Python (pattern like
   `load_scene_headless.py`) loads scene, plays timeline deterministically, exits.
4. **Ground-truth logging:** per frame, write `timestamp`, root position +
   orientation, joint positions — in the source-agnostic schema, under an
   `Environment/Subject/Action`-style dir key. Emit activity labels as
   **frame-range segments** (MM-Fi `Segments` style), one segment per activity.
   (Radar points get added in Checkpoint 3; same file layout.)
5. **MP4 render:** render product on `/World/Camera` → MP4 in
   `/quang/omniverse/out/`. Drive character from Python/command files only — do
   NOT rely on `omni.anim.behavior.ui` (throws harmless `IWindowing` /
   `_agent_combo` errors headless; ignore them).
6. **Reusable streaming launcher (staged, not required):** wrapper for
   `isaac-sim.streaming.sh --allow-root
   --/exts/omni.kit.livestream.app/primaryStream/publicIp=<IP>` (6.0 flag; old
   `--/app/livestream/publicEndpointAddress` is deprecated). For on-campus testing.

### Acceptance
Headless run completes enter→sit→idle→exit with correct routing (no wall-clip),
produces a playable MP4 from `/World/Camera`, and writes a per-frame ground-truth
motion file (position + pose + label).

---

## Checkpoint 3 — RTX Radar capture + paired labels (the dataset)

**Scope:** add the wall radar targeting the IWR6843, capture point clouds while
the character runs the sequence, write paired per-frame radar + ground-truth for a
batch of runs.

### Tasks
1. **Introspect RTX Radar first (empirical).** Create a radar with
   `IsaacSensorCreateRtxRadar`, then dump `prim.GetAttributes()` (name + value) to
   list what THIS 6.0 build actually exposes. This is the ground truth on which
   IWR6843 params are settable vs go in the gap column — trust this over the docs.
2. **Author the radar.** Relocate `/World/Radar` to the chosen wall at 1.5 m,
   horizontal aim. Create via `isaacsim.sensors.experimental.rtx` `Radar`
   (OmniRadar prim, `OmniSensorGenericRadarWpmDmatAPI`), `tickRate=10`.
3. **Parameterize toward the IWR6843** using the settable attributes from step 1
   (start from the closest built-in radar profile; adjust FoV, range, tick, and
   material returns toward the datasheet). Record every IWR6843 parameter that
   CANNOT be set as the documented **sim-to-real gap**.
4. **Enable Motion BVH** (mandatory — no Doppler / no useful radar without it):
   `--/renderer/raytracingMotion/enabled=true`
   `--/renderer/raytracingMotion/enableHydraEngineMasking=true`
   `--/renderer/raytracingMotion/enabledForHydraEngines='0,1,2,3,4'`
   (or `SimulationApp({"enable_motion_bvh": True})`).
5. **Capture.** Attach GMO annotator
   (`IsaacExtractRTXSensorPointCloudNoAccumulator`); optionally Debug Draw to check
   points track the person. Reference: `create_radar_basic.py`.
6. **Write paired frames (MM-Fi format).** Per frame: radar point cloud as
   `N x 5` float32 `(x,y,z,d,I)` `.bin`, right-handed, after **0.5 s temporal
   aggregation** (MM-Fi targets ~128 pts/frame). **Store the natural variable
   point count N** (do NOT pad/downsample to a fixed size at write time) and log
   N per frame so the point-count distribution is inspectable. Fixing to a
   constant size (128/64/256) is a **loader-time** step for the model, not a
   storage step. Include the Checkpoint-2 ground-truth fields and frame-range
   segment labels. One `Environment/Subject/Action` dir/run.
7. **Batch with variation.** ~8–10 runs varying entry point, walk speed, path,
   idle duration. Same taxonomy each run.

### Known constraints / gotchas
- Motion BVH is VRAM-heavy — fine on the 24 GB RTX 3090 for scripted runs.
- 6.0 GA: RTX Radar autotriggers regardless of `tickRate` (documented; acceptable).
- Not all IWR6843 waveform params are settable (disc. #373) — expected; document.
- Use `isaacsim.*` import paths (not deprecated `omni.isaac.*`).

### Acceptance
For a run: a saved file with time-synced radar point clouds + per-frame
ground-truth (position, pose, label) covering all classes, replayable, with radar
points visibly tracking the character; plus a written list of matched-vs-gap
IWR6843 parameters. Batch: ~8–10 such runs with visible variation.

---

## Defaults assumed (change if wrong)
- Radar tick **10 Hz**; first batch **~8–10 runs**; one human; one wall radar at
  1.5 m; play-once per run. Wall choice: Claude Code selects + reports.

## Deferred (not blocking delivery)
- **Live streaming**: native WebRTC media socket (UDP 47998) does not open in the
  container on 5.1 or 6.0 (reproduced; upstream). Later options: 6.0 Docker-Compose
  web viewer, or native Mac client on-campus. MP4 is the working viewer meanwhile.
- Multi-person (counting); pose-estimation modeling; real-IWR6843-over-MQTT path
  reconstruction (schema designed now so it drops in later); sim-to-real domain
  adaptation.