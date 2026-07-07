#!/usr/bin/env python3
"""
run_checkpoint2.py — Checkpoint 2: scripted human sequence + MP4 + ground truth.

Thin wrapper over lapras_human (the deterministic UsdSkel drive). Renders either
a top-down or interior camera to MP4 and logs per-frame ground truth.

Run:
  /isaac-sim/python.sh /quang/omniverse/run_checkpoint2.py --camera top
"""
from __future__ import annotations
import argparse
import os
import sys

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--env", default="E01")
parser.add_argument("--subject", default="S01")
parser.add_argument("--action", default="A01")
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
parser.add_argument("--fps", type=float, default=30.0)
parser.add_argument("--walk-speed", type=float, default=1.0)
parser.add_argument("--idle-sec", type=float, default=3.0)
parser.add_argument("--yaw-offset", type=float, default=0.0, help="deg added to facing (calibration)")
parser.add_argument("--camera", choices=["top", "interior"], default="top")
parser.add_argument("--width", type=int, default=0, help="0 = auto (1024 top / 1280 interior)")
parser.add_argument("--height", type=int, default=0)
parser.add_argument("--no-mp4", action="store_true")
args, _ = parser.parse_known_args()

if args.width == 0 or args.height == 0:
    if args.camera == "top":
        args.width = args.width or 1024
        args.height = args.height or 1024
    else:
        args.width = args.width or 1280
        args.height = args.height or 720

sim = SimulationApp({"headless": True, "width": args.width, "height": args.height})

import carb  # noqa: E402
import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
for _ in range(5):
    sim.update()

import cv2  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Usd, UsdGeom, Gf  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lapras_dataset import RunWriter  # noqa: E402
import lapras_human  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "smart_room.usda")


def log(m):
    print(m, flush=True)


def make_top_camera(stage):
    """A camera high above the room centre looking straight down (-Z), up = +Y
    (so +X is right, +Y is up / far wall at top). Frames the 5x6 m room."""
    cam = UsdGeom.Camera.Define(stage, "/World/TopCamera")
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(2.5, 3.0, 9.0))   # above room centre
    cam.CreateFocalLengthAttr(45.0)                    # ~7.2 m FoV at 9 m -> fits 5x6
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(36.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 50.0))
    return "/World/TopCamera"


def main() -> int:
    ctx = omni.usd.get_context()
    ctx.open_stage(SCENE)
    for _ in range(20):
        sim.update()
    stage = ctx.get_stage()
    assets = get_assets_root_path()

    human = lapras_human.build_scene_and_bake(
        stage, lambda n=1: [sim.update() for _ in range(n)], assets,
        fps=args.fps, walk_speed=args.walk_speed, idle_sec=args.idle_sec,
        yaw_offset=args.yaw_offset, log=log)
    n_frames = human.n_frames

    cam_path = make_top_camera(stage) if args.camera == "top" else "/World/Camera"
    log(f"[cam] rendering {args.camera} camera ({cam_path}) at {args.width}x{args.height}")

    out_dir = os.path.join(args.out, args.env, args.subject, args.action)
    os.makedirs(out_dir, exist_ok=True)
    do_mp4 = not args.no_mp4
    rgb_annot = vw = None
    if do_mp4:
        rp = rep.create.render_product(cam_path, (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("LdrColor")
        rgb_annot.attach(rp)
        vw = cv2.VideoWriter(os.path.join(out_dir, "video.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))

    writer = RunWriter(
        args.out, env=args.env, subject=args.subject, action=args.action, fps=args.fps,
        sensor_pose={"pos": [4.9, 3.0, 1.5], "aim": [-1, 0, 0], "wall": "right"},
        coord_note="room USD Z-up metres", extra_meta={"driver": "deterministic UsdSkel"})

    tl = omni.timeline.get_timeline_interface()
    settings = carb.settings.get_settings()
    settings.set("/app/player/useFixedTimeStepping", True)
    tl.set_time_codes_per_second(args.fps)
    tl.set_play_every_frame(True)
    tl.set_start_time(0.0)
    tl.set_end_time((n_frames - 1) / args.fps)
    tl.set_looping(False)
    tl.play()
    for _ in range(3):
        omni.kit.app.get_app().update()

    read_gt = human.make_reader()
    log(f"[run] rendering + logging {n_frames} frames")
    for f in range(n_frames):
        tl.set_current_time(f / args.fps)
        omni.kit.app.get_app().update()
        if f % 50 == 0:
            log(f"  frame {f}/{n_frames}")
        rpos, rquat, joints = read_gt(f)
        writer.add_frame(timestamp=f / args.fps, root_pos=rpos, root_quat=rquat,
                         label=human.frame_labels[f], joints=joints,
                         joint_names=human.skel_joints if joints is not None else None)
        if do_mp4:
            arr = np.asarray(rgb_annot.get_data())
            if arr.size >= args.height * args.width * 4:
                img = np.ascontiguousarray(arr, dtype=np.uint8).reshape(args.height, args.width, 4)
                vw.write(cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR))

    if do_mp4:
        vw.release()
        log(f"[mp4] wrote {os.path.join(out_dir, 'video.mp4')}")
    out = writer.finalize()
    log(f"[ok] {out}")
    tl.stop()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        sim.close()
    sys.exit(code)
