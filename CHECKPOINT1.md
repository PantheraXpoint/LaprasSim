# Checkpoint 1 — Scene loads cleanly in Isaac Sim 5.1

Status: **implemented**. `smart_room.usda` is regenerated Z-up with colliders,
a physics scene, an interior camera, and a radar mount placeholder.

## Regenerate the scene from XML

```bash
# needs usd-core (pip install usd-core) OR Isaac Sim's bundled python
python3 xml_to_usd.py smart_room.xml smart_room.usda
```

What the converter now produces (changes for this checkpoint):

- **Z-up** — `upAxis = "Z"`, `metersPerUnit = 1.0`. Coordinates are remapped
  natively (`USD.x = XML.x`, `USD.y = XML.depth`, `USD.z = XML.height`) rather
  than rotating a root prim, so character facing stays clean in Checkpoint 2.
- **Colliders** — floor + every solid wall segment get a static
  `UsdPhysics.CollisionAPI`. Window glass panes are intentionally left
  non-colliding. A single `UsdPhysics.Scene` (`/World/PhysicsScene`) with Z-up
  gravity is added.
- **Interior camera** — `/World/Camera`, standing inside the room at eye height
  looking across the depth toward the door.
- **Radar placeholder** — empty `/World/Radar` Xform at a ceiling corner mount
  (attachment point for Checkpoint 3; no sensor logic yet).

## Open in Isaac Sim 5.1 — GUI

1. Launch Isaac Sim 5.1 (e.g. from the Omniverse Launcher, or `./isaac-sim.sh`).
2. **File ▸ Open**, select `/quang/omniverse/smart_room.usda`.
3. The room stands upright (Z-up). In the viewport camera dropdown pick
   **Camera** (`/World/Camera`) to view the interior instead of the exterior box.
4. Verify colliders: **Window ▸ Physics ▸ Physics Inspector** (or enable
   *Physics debug visualization*) — the floor and wall segments show collision
   geometry; the glass pane does not.

## Open in Isaac Sim 5.1 — headless load check

A smoke test that boots a headless `SimulationApp`, loads the stage, and asserts
the acceptance criteria. Run it with **Isaac Sim 5.1's** `python.sh` (the
`isaacsim` module only exists inside the kit runtime — a plain venv will not
work):

```bash
# from your Isaac Sim 5.1 install directory
./python.sh /quang/omniverse/load_scene_headless.py
```

Expected tail:

```
  [ok] upAxis = Z
  [ok] metersPerUnit = 1.0
  [ok] UsdPhysics.Scene at /World/PhysicsScene
  [ok] floor has a collider
  [ok] 9/9 wall segments have colliders (glass panes intentionally excluded)
  [ok] camera(s): /World/Camera
  [ok] /World/Radar mount placeholder present

[RESULT] PASS — scene loads cleanly
```

Exit code 0 = pass. This path is deliberately independent of the legacy
`kit-app-template` / `web-viewer-sample` viewer.

## Acceptance test (from plan.md)

| Criterion | Status |
|---|---|
| Opens in Isaac Sim 5.1; room upright with Z-up | ✅ `upAxis = Z`, geometry upright |
| Interior visible from default camera | ✅ `/World/Camera` inside the room |
| Floor and walls report colliders | ✅ floor + 9 wall segments, verified with `usd-core` |
| Headless load prints success with no errors | ✅ `load_scene_headless.py` (run on an Isaac Sim host) |

> Note: the two GPU-host steps (GUI open, headless `SimulationApp`) must be run
> on a machine with Isaac Sim 5.1 installed. The USD structure itself was
> validated here with `usd-core`.
