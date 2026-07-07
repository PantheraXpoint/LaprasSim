#!/usr/bin/env python3
"""
run_checkpoint3.py — Checkpoint 3: RTX Radar capture + paired dataset.

Everything Checkpoint 2 does (deterministic scripted human + per-frame ground
truth via lapras_human) PLUS a wall-mounted RTX Radar that captures point clouds
while the character runs the sequence. Output is MM-Fi format:

  out/<E>/<S>/<A>/
    ground_truth.npz      per-frame root pose + joints (from lapras_human)
    action_segments.csv   MM-Fi frame-range labels
    meta.json             run metadata
    radar/frameNNNNNN.bin N x 5 float32 (x,y,z,d,I), 0.5 s aggregated (MM-Fi)
    radar/point_counts.csv  true N per frame
    radar_params.json     radar attributes + matched-vs-gap IWR6843 list
    video.mp4             optional camera render (--no-mp4 to skip)

Requires Motion BVH (enabled below) — mandatory for radar Doppler.

Run:
  /isaac-sim/python.sh /quang/omniverse/run_checkpoint3.py \
      --env E01 --subject S01 --action A01
"""
from __future__ import annotations
import argparse
import json
import math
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
parser.add_argument("--yaw-offset", type=float, default=0.0)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--no-mp4", action="store_true")
parser.add_argument("--agg-window", type=float, default=0.5, help="radar aggregation window (s)")
args, _ = parser.parse_known_args()

# Motion BVH is MANDATORY for RTX Radar Doppler.
sim = SimulationApp({"headless": True, "enable_motion_bvh": True,
                     "width": args.width, "height": args.height})

import carb  # noqa: E402
import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from omni.replicator.core import Writer  # noqa: E402
from isaacsim.core.experimental.utils.app import enable_extension  # noqa: E402

enable_extension("isaacsim.sensors.rtx.nodes")
for _ in range(5):
    sim.update()

import cv2  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from isaacsim.sensors.experimental.rtx import (  # noqa: E402
    Radar, RadarSensor, parse_generic_model_output_data)
from pxr import Usd, UsdGeom, Gf  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lapras_dataset import RunWriter, aggregate_radar_frames, RADAR_NCOLS  # noqa: E402
import lapras_human  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "smart_room.usda")


def log(m):
    print(m, flush=True)


def sim_step(n=1):
    for _ in range(n):
        sim.update()


# The RTX radar's boresight is sensor local +X. To aim world -X (into the room
# from the right wall) rotate 180 deg about Z -> wxyz (0,0,0,1). Verified
# empirically (tools/sweep_wall.py): only this orientation returns detections.
RADAR_AIM_QUAT = np.array([0.0, 0.0, 0.0, 1.0])   # qz180


# IWR6843 target parameters, and which map onto settable radar attributes.
IWR6843_TARGET = {
    "carrier_frequency_hz": 62.0e9,     # 60-64 GHz band (owned sensor)
    "wavelength_mm": 3.0e8 / 62.0e9 * 1e3,
    "max_range_m": 12.0,                # indoor room
    "az_fov_deg": 60.0,                 # ISK ~ +/-60 deg
    "el_fov_deg": 20.0,
    "tick_rate_hz": 10.0,
}


def author_iwr6843(rprim):
    """Set the settable radar attributes toward the IWR6843; return matched/gap lists."""
    S = "omni:sensor:WpmDmat:scan:s001:"
    settable = [
        (S + "carrierFrequency", IWR6843_TARGET["carrier_frequency_hz"]),
        ("omni:sensor:WpmDmat:waveLengthMm", IWR6843_TARGET["wavelength_mm"]),
        (S + "maxRangeM", IWR6843_TARGET["max_range_m"]),
        (S + "maxAzAngDeg", IWR6843_TARGET["az_fov_deg"]),
        (S + "maxElAngDeg", IWR6843_TARGET["el_fov_deg"]),
        (S + "txAntennaAzDeg", Gf.Vec2f(-60.0, 60.0)),
        (S + "rxAntennaAzDeg", Gf.Vec2f(-60.0, 60.0)),
        ("omni:sensor:tickRate", IWR6843_TARGET["tick_rate_hz"]),
    ]
    matched, gap = [], []
    for name, val in settable:
        a = rprim.GetAttribute(name)
        if a and a.IsValid():
            try:
                a.Set(val)
                matched.append({"attr": name, "set_to": _jsonable(val)})
            except Exception as exc:
                gap.append({"attr": name, "reason": f"set failed: {exc}"})
        else:
            gap.append({"attr": name, "reason": "attribute not present in this build"})
    # documented gaps (not exposed / geometry-fixed) — see GitHub disc. #373
    gap += [
        {"param": "MIMO virtual array (3 TX / 4 RX = 12 channels)",
         "reason": "profile uses gain tables (array element counts = 0); exact "
                   "virtual-array geometry/steering not settable"},
        {"param": "ISK antenna radiation pattern", "reason": "not exposed; approximated by gain tables"},
        {"param": "on-chip CFAR / DoA processing", "reason": "RTX model uses its own detector; not IWR6843 firmware"},
        {"param": "chirp bandwidth -> range resolution",
         "reason": "changing bandwidth cascades to many coupled params; left at profile default"},
    ]
    return matched, gap


def _jsonable(v):
    if isinstance(v, Gf.Vec2f):
        return [float(v[0]), float(v[1])]
    return float(v)


def main() -> int:
    ctx = omni.usd.get_context()
    ctx.open_stage(SCENE)
    sim_step(20)
    stage = ctx.get_stage()
    # ensure /World exists on the pxr stage before radar creation (Fabric sync)
    UsdGeom.Xform.Define(stage, "/World")
    assets = get_assets_root_path()

    # ------------------------------------------------ human (shared drive)
    human = lapras_human.build_scene_and_bake(
        stage, sim_step, assets, fps=args.fps, walk_speed=args.walk_speed,
        idle_sec=args.idle_sec, yaw_offset=args.yaw_offset, log=log)
    n_frames = human.n_frames

    # ------------------------------------------------ radar on the right wall
    # read the mount pose authored by the converter (/World/Radar), fall back to
    # the known right-wall position.
    radar_prim_mount = stage.GetPrimAtPath("/World/Radar")
    mount = Gf.Vec3d(4.9, 3.0, 1.5)
    if radar_prim_mount and radar_prim_mount.IsValid():
        t = UsdGeom.Xformable(radar_prim_mount).GetLocalTransformation().ExtractTranslation()
        if t.GetLength() > 0:
            mount = t
    log(f"[radar] mount at {tuple(round(float(x),2) for x in mount)} aim -X (boresight +X, Zrot180)")
    radar = Radar("/World/RadarSensor", translations=np.array([mount[0], mount[1], mount[2]]),
                  orientations=RADAR_AIM_QUAT, aux_output_level="BASIC")
    rprim = stage.GetPrimAtPath(str(radar.paths[0]))

    matched, gap = author_iwr6843(rprim)
    log(f"[radar] IWR6843 params: {len(matched)} matched, {len(gap)} in gap column")

    sensor = RadarSensor(radar, annotators=[])
    latest = {"gmo": None}

    class GmoWriter(Writer):
        def __init__(self):
            self.data_structure = "renderProduct"   # REQUIRED (else 0 detections)
            self.annotators = [rep.annotators.get("GenericModelOutput")]
        def write(self, data):
            for _rp, rp_data in data.get("renderProducts", {}).items():
                raw = rp_data.get("GenericModelOutput")
                if isinstance(raw, dict):
                    raw = raw.get("data")
                latest["gmo"] = parse_generic_model_output_data(raw)

    rep.WriterRegistry.register(GmoWriter)
    sensor.attach_writer("GmoWriter")

    # ------------------------------------------------ optional MP4
    out_dir = os.path.join(args.out, args.env, args.subject, args.action)
    os.makedirs(out_dir, exist_ok=True)
    do_mp4 = not args.no_mp4
    rgb_annot = vw = None
    if do_mp4:
        rp = rep.create.render_product("/World/Camera", (args.width, args.height))
        rgb_annot = rep.AnnotatorRegistry.get_annotator("LdrColor")
        rgb_annot.attach(rp)
        vw = cv2.VideoWriter(os.path.join(out_dir, "video.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))

    # ------------------------------------------------ dataset writer
    writer = RunWriter(
        args.out, env=args.env, subject=args.subject, action=args.action, fps=args.fps,
        sensor_pose={"pos": [float(mount[0]), float(mount[1]), float(mount[2])],
                     "aim": [-1, 0, 0], "wall": "right", "boresight": "+Z(local) -> -X(world)"},
        coord_note="room USD Z-up metres; radar points in sensor frame, right-handed",
        extra_meta={"driver": "deterministic UsdSkel (test biped)",
                    "aggregation_window_s": args.agg_window,
                    "radar_target": "TI IWR6843 (approx; see radar_params.json)"},
    )

    # ------------------------------------------------ play + capture
    tl = omni.timeline.get_timeline_interface()
    settings = carb.settings.get_settings()
    settings.set("/app/player/useFixedTimeStepping", True)
    tl.set_time_codes_per_second(args.fps)
    tl.set_play_every_frame(True)
    tl.set_start_time(0.0)
    tl.set_end_time((n_frames - 1) / args.fps)
    tl.set_looping(False)
    tl.play()
    sim_step(5)  # warm up render + radar

    read_gt = human.make_reader()
    raw_radar = []   # per-frame N x 5 (before aggregation)

    log(f"[run] capturing {n_frames} frames (radar + GT{' + MP4' if do_mp4 else ''})")
    for f in range(n_frames):
        tl.set_current_time(f / args.fps)
        sim.update()   # SimulationApp.update drives radar render + GMO writer
        if f % 25 == 0:
            log(f"  frame {f}/{n_frames}")

        # ground truth
        rpos, rquat, joints = read_gt(f)
        writer.add_frame(timestamp=f / args.fps, root_pos=rpos, root_quat=rquat,
                         label=human.frame_labels[f], joints=joints,
                         joint_names=human.skel_joints if joints is not None else None)

        # radar points -> N x 5 (x, y, z, d=rv_ms, I=scalar)
        g = latest["gmo"]
        n = int(getattr(g, "numElements", 0)) if g is not None else 0
        if n > 0:
            x = np.asarray(g.x[:n], dtype=np.float32)
            y = np.asarray(g.y[:n], dtype=np.float32)
            z = np.asarray(g.z[:n], dtype=np.float32)
            rv = getattr(g, "rv_ms", None)
            sc = getattr(g, "scalar", None)
            d = np.asarray(rv[:n], dtype=np.float32) if rv is not None else np.zeros(n, np.float32)
            inten = np.asarray(sc[:n], dtype=np.float32) if sc is not None else np.zeros(n, np.float32)
            raw_radar.append(np.stack([x, y, z, d, inten], axis=1).astype(np.float32))
        else:
            raw_radar.append(np.zeros((0, RADAR_NCOLS), dtype=np.float32))

        if do_mp4:
            arr = np.asarray(rgb_annot.get_data())
            if arr.size >= args.height * args.width * 4:
                img = np.ascontiguousarray(arr, dtype=np.uint8).reshape(args.height, args.width, 4)
                vw.write(cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR))

    if do_mp4:
        vw.release()

    # ------------------------------------------------ aggregate + write radar
    log("[radar] aggregating (MM-Fi 0.5 s window) + writing bins")
    agg = aggregate_radar_frames(raw_radar, fps=args.fps, window_s=args.agg_window)
    counts = []
    for f, frame in enumerate(agg):
        n = writer.write_radar_frame(f, frame)
        counts.append(n)
    raw_total = sum(len(r) for r in raw_radar)
    log(f"[radar] raw pts={raw_total}, aggregated pts/frame: "
        f"min={min(counts)} med={int(np.median(counts))} max={max(counts)}")

    # ------------------------------------------------ radar params doc
    all_attrs = {}
    for a in rprim.GetAttributes():
        v = a.Get()
        if v is not None:
            try:
                json.dumps(v)
                all_attrs[a.GetName()] = v
            except TypeError:
                all_attrs[a.GetName()] = str(v)
    with open(os.path.join(out_dir, "radar_params.json"), "w") as fp:
        json.dump({
            "target_sensor": "TI IWR6843 (60-64 GHz FMCW, 3TX/4RX)",
            "sim_model": "Isaac RTX Radar WPM/DMAT (marketName=Generic)",
            "matched_settable": matched,
            "gap": gap,
            "all_radar_attributes": all_attrs,
        }, fp, indent=2)

    out = writer.finalize()
    log(f"[ok] paired radar + ground truth written to {out}")
    tl.stop()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        sim.close()
    sys.exit(code)
