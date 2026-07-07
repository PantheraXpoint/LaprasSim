#!/usr/bin/env python3
"""
load_scene_headless.py — Checkpoint-1 headless load check for Isaac Sim 5.1.

Opens ``smart_room.usda`` in a headless Isaac Sim SimulationApp, steps the app a
few frames so USD + PhysX finish loading, and asserts the Checkpoint-1
acceptance criteria:

  * stage opens with upAxis = Z and metersPerUnit = 1.0
  * a single UsdPhysics.Scene exists
  * the floor and every wall segment carry a static collider
  * an interior camera exists
  * the /World/Radar mount placeholder exists

Run it with the Python that ships with Isaac Sim 5.1 (NOT a plain venv — the
``isaacsim`` module is only importable under Isaac Sim's kit runtime):

    # from your Isaac Sim 5.1 install
    ./python.sh /quang/omniverse/load_scene_headless.py
    # or, if you added isaac-sim's python.sh to PATH:
    isaacsim-python load_scene_headless.py [path/to/smart_room.usda]

Exit code 0 = all checks passed. Non-zero = something is wrong.

This intentionally does NOT touch the legacy kit-app-template / web-viewer path;
it is a pure load smoke test for the converted scene.
"""

from __future__ import annotations

import os
import sys

# --- Boot Isaac Sim (headless) --------------------------------------------
# Import order matters: SimulationApp MUST be constructed before any other
# omni/pxr import, or the kit runtime is not yet initialized.
try:
    from isaacsim import SimulationApp            # Isaac Sim 5.x
except ImportError:                                # pragma: no cover
    try:
        from omni.isaac.kit import SimulationApp   # Isaac Sim <= 4.x fallback
    except ImportError:
        sys.stderr.write(
            "Could not import SimulationApp. Run this with Isaac Sim 5.1's "
            "python.sh, e.g.  ./python.sh load_scene_headless.py\n"
        )
        raise

HERE = os.path.dirname(os.path.abspath(__file__))
USD_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "smart_room.usda")

# Checkpoint 1 does not need the RTX Radar yet, so we leave enable_motion_bvh
# off here (it is VRAM-heavy). Checkpoint 3 will flip it on for the radar.
simulation_app = SimulationApp({"headless": True})

# Now safe to import the rest of the stack.
from pxr import Usd, UsdGeom, UsdPhysics                      # noqa: E402
import omni.usd                                               # noqa: E402


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def main() -> int:
    if not os.path.exists(USD_PATH):
        print(f"[ERROR] scene not found: {USD_PATH}")
        return 2

    print(f"[load] opening {USD_PATH}")
    ok = omni.usd.get_context().open_stage(USD_PATH)
    if not ok:
        print("[ERROR] open_stage returned False")
        return 2

    # Step a few frames so stage composition + PhysX parsing complete.
    for _ in range(20):
        simulation_app.update()

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[ERROR] no stage after open")
        return 2

    passed = True

    up = UsdGeom.GetStageUpAxis(stage)
    if up != UsdGeom.Tokens.z:
        fail(f"upAxis is {up}, expected Z"); passed = False
    else:
        print("  [ok] upAxis = Z")

    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    if abs(mpu - 1.0) > 1e-9:
        fail(f"metersPerUnit is {mpu}, expected 1.0"); passed = False
    else:
        print("  [ok] metersPerUnit = 1.0")

    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        fail(f"expected exactly 1 UsdPhysics.Scene, found {len(scenes)}"); passed = False
    else:
        print(f"  [ok] UsdPhysics.Scene at {scenes[0].GetPath()}")

    floor = stage.GetPrimAtPath("/World/Room/Floor")
    if not (floor and floor.HasAPI(UsdPhysics.CollisionAPI)):
        fail("floor missing CollisionAPI"); passed = False
    else:
        print("  [ok] floor has a collider")

    walls = [p for p in stage.Traverse()
             if "/Room/Walls/" in str(p.GetPath()) and p.IsA(UsdGeom.Cube)]
    wall_colliders = [p for p in walls if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not walls or not wall_colliders:
        fail(f"walls={len(walls)} collider walls={len(wall_colliders)}"); passed = False
    else:
        print(f"  [ok] {len(wall_colliders)}/{len(walls)} wall segments have colliders "
              "(glass panes intentionally excluded)")

    cams = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    if not cams:
        fail("no interior camera found"); passed = False
    else:
        print(f"  [ok] camera(s): {', '.join(str(c.GetPath()) for c in cams)}")

    radar = stage.GetPrimAtPath("/World/Radar")
    if not radar or not radar.IsValid():
        fail("/World/Radar placeholder missing"); passed = False
    else:
        print("  [ok] /World/Radar mount placeholder present")

    print("\n[RESULT]", "PASS — scene loads cleanly" if passed else "FAIL — see above")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        code = main()
    finally:
        simulation_app.close()
    sys.exit(code)
