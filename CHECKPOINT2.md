# Checkpoint 2 — Human + scripted sequence + MP4 + ground truth

Status: **implemented**. A headless run drives one human character through the
fixed room-activity sequence, renders a camera to MP4, and logs per-frame
ground-truth motion (root pose + joints) with frame-range activity labels — the
reconstruction target for the radar dataset. No radar yet (Checkpoint 3).

Activity taxonomy (per-frame labels): `enter → walk → sit → idle →
sit_to_stand → exit`.

## Deviation from plan2.md (important)

`plan2.md` assumed the old `omni.anim.people` **command file** (`Character
GoTo/Sit/Idle`). **That system does not exist in Isaac Sim 6.0.** Its
replacement (`isaacsim.replicator.agent`, IRA 1.6.7) only exposes
`wander`/`patrol` behaviours (walk + idle, no scripted sit), and the live
behaviour-agent runtime proved intractable headless (metropolis agent lifecycle,
navmesh baking, and API application on referenced prims all failed).

**We therefore drive the human deterministically with pure USD/UsdSkel** — no
behaviour agent, no navmesh. This is also *better for a dataset*: it is exactly
reproducible and the authored trajectory *is* the ground truth.

## How it works (`lapras_human.py` + `run_checkpoint2.py`)

- **Character:** the local test biped
  `${isaacsim.replicator.agent.core}/data/test_scenes/test_biped/biped_demo_meters.usd`.
  Its skeleton is the same `Root/Pelvis/R_UpLeg…` **"Human" rig** as the
  motion-library clips (81/81 joints), so clips bind directly with **no
  retargeting**. (The cloud Isaac People characters use a different Reallusion
  skeleton — 0 shared joints — which is why they need the runtime retargeter.)
- **Motion clips** (from cloud `Isaac/People/MotionLibrary/HumanMotionLibrary.usd`):
  `MoveWalk/WalkForward`, `Sit/SitAndStandChair`, `Idle/Idle`.
- **Baked animation:** one `SkelAnimation` is authored per run — joint
  **rotations** come from the clips (unit-safe), bone translations/scales come
  from the biped's own rest pose.
- **Trajectory = ground truth:** the SkelRoot's parent Xform is driven along
  table-avoiding waypoints (translate + yaw); those authored samples are logged
  as the ground-truth path.
- **Fixups:** the biped is authored Y-up, so a constant `RotateX(+90)` stands it
  upright in the Z-up room; the up-righting mirrors the ground plane, so the
  facing yaw uses the **negated** heading; yaw **slews** so corners are turned
  gradually; the walk clip's cadence is locked to **distance travelled** (no
  foot-slide / no marching in place); the body **lowers ~0.4 m onto the seat**
  during the sit.

## Run it

```bash
# top-down view (default), ~20 s sequence
/isaac-sim/python.sh /quang/omniverse/run_checkpoint2.py \
    --env E01 --subject S01 --action A01 --camera top --fps 24 --idle-sec 2

# interior/side view instead of top-down
/isaac-sim/python.sh /quang/omniverse/run_checkpoint2.py --camera interior
```

Useful args: `--camera {top,interior}`, `--walk-speed` (m/s), `--idle-sec`,
`--fps`, `--yaw-offset` (facing calibration), `--no-mp4`, `--width/--height`.

## Output (MM-Fi-style `Environment/Subject/Action` key)

```
out/E01/S01/A01/
  video.mp4            camera render (top-down or interior)
  ground_truth.npz     timestamps, root_pos, root_quat (wxyz), labels,
                       joints (F x 81 x 3), joint_names
  action_segments.csv  MM-Fi frame-range labels, e.g.
                       enter:1-19; walk:20-129; sit:130-234; idle:235-258;
                       sit_to_stand:259-363; walk:364-476; exit:477-496
  meta.json            fps, sensor pose, taxonomy, coordinate notes
```

The dataset writer (`lapras_dataset.py`, source-agnostic) is shared with
Checkpoint 3 so real IWR6843-over-MQTT data can reuse the same layout.

## Acceptance test (from plan2.md)

| Criterion | Status |
|---|---|
| Headless run completes enter→sit→idle→exit | ✅ full taxonomy, deterministic |
| Correct routing, no wall-clip | ✅ waypoints route around the meeting table |
| Playable MP4 from the camera | ✅ `video.mp4` (cv2 `mp4v`; `omni.videoencoding` segfaults — avoided) |
| Per-frame ground-truth motion (position + pose + label) | ✅ `ground_truth.npz` + `action_segments.csv` |

> Runs on an Isaac Sim 6.0 GPU host (`enable_motion_bvh` not required here).
> Motion clips stream from the cloud asset root on first load.
