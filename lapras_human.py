#!/usr/bin/env python3
"""
lapras_human.py — deterministic scripted-human drive shared by Checkpoints 2 & 3.

Pure USD/UsdSkel (no live behavior agent / navmesh). Import AFTER SimulationApp
has booted (uses pxr). The caller supplies the open stage, a `sim_step` callable
that pumps `SimulationApp.update()`, and the Isaac assets root URL.

Pipeline (see CHECKPOINT2.md):
  * reference the local test biped (its skeleton == the motion-library "Human"
    rig, 81/81 joints, so clips bind directly with no retargeting)
  * bake ONE SkelAnimation for the run from motion-library clips: joint
    ROTATIONS come from the clips (unit-safe), bone translations/scales from the
    biped's own rest pose
  * drive the SkelRoot parent Xform (translate + yaw) along table-avoiding
    waypoints -> that authored path IS the ground-truth trajectory
  * biped skeleton is Y-up: a constant RotateX(+90) stands it upright in Z-up

Returns a `HumanRun` whose `.make_reader()` (call after `timeline.play()`) yields
`read_gt(frame) -> (root_pos, root_quat_wxyz, joints_Nx3)`.
"""
from __future__ import annotations
import math

from pxr import Usd, UsdGeom, UsdSkel, Gf, Vt  # noqa: E402

BIPED = ("/isaac-sim/extscache/isaacsim.replicator.agent.core-1.6.7+110.1.1/"
         "data/test_scenes/test_biped/biped_demo_meters.usd")
MOTION_LIB_REL = "/Isaac/People/MotionLibrary/HumanMotionLibrary.usd"
CLIP_PATHS = {
    "walk": "/World/HumanMotionLibrary/BuiltinActions/MoveWalk/WalkForward",
    "sit":  "/World/HumanMotionLibrary/BuiltinActions/Sit/SitAndStandChair",
    "idle": "/World/HumanMotionLibrary/BuiltinActions/Idle/Idle",
}

# --- room geometry / scripted path (room USD Z-up metres) ------------------
# Door ~ (4.5, 6). Target chair-3 @ (1.25, 2.7), left of the meeting table which
# spans x[1.65,3.15] y[1.2,4.2]; routes stay north/left of the table (no clip).
DEFAULT_CHAIR = (1.25, 2.7)
# Walk paths begin/end exactly at the chair so there is no gap/shuffle before the
# sit (the person arrives at the seat and sits straight away).
DEFAULT_WALK_IN = [(4.3, 5.5), (1.0, 5.0), DEFAULT_CHAIR]
DEFAULT_WALK_OUT = [DEFAULT_CHAIR, (1.0, 5.0), (4.4, 5.8)]
SIT_HEADING_DEG = 0.0                # face +X toward the table while seated
# The Y-up->Z-up up-righting (RotateX 90) mirrors the biped's ground plane, so the
# world facing is the NEGATED travel heading plus this offset. yaw = -heading +
# BIPED_FWD_OFFSET_DEG. Tune the offset (or --yaw-offset) if facing looks rotated.
BIPED_FWD_OFFSET_DEG = 180.0
# Max yaw change per frame (deg) so corners are rounded (turn while walking)
# instead of snapping/spinning in place.
MAX_TURN_DEG_PER_FRAME = 9.0
# How far to lower the SkelRoot (metres) when fully seated, so the body rests on
# the chair seat (~0.45 m) instead of hovering at standing pelvis height.
SEAT_DROP_M = 0.40
# Foot-slide fix: advance the walk clip by DISTANCE travelled (clip timecodes per
# metre) instead of wall-clock time, so legs only cycle when the body moves and
# the stride stays locked to travel. Tune to taste (higher = quicker cadence).
WALK_CLIP_TC_PER_M = 45.0


def _v2(pts):
    return [Gf.Vec2d(float(p[0]), float(p[1])) for p in pts]


def polyline_length(pts):
    return sum((pts[i + 1] - pts[i]).GetLength() for i in range(len(pts) - 1))


def sample_polyline(pts, s):
    """Point at arc-length s along the polyline; also returns heading (deg, yaw Z)."""
    acc = 0.0
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        L = seg.GetLength()
        if acc + L >= s or i == len(pts) - 2:
            t = (s - acc) / L if L > 1e-9 else 0.0
            t = max(0.0, min(1.0, t))
            p = pts[i] + seg * t
            heading = math.degrees(math.atan2(seg[1], seg[0]))
            return p, heading
        acc += L
    return pts[-1], 0.0


class HumanRun:
    def __init__(self, stage, skel_prim, skel, skel_joints, n_frames, frame_labels,
                 char_path="/World/Characters/P1"):
        self.stage = stage
        self.skel_prim = skel_prim
        self.skel = skel
        self.skel_joints = skel_joints
        self.n_frames = n_frames
        self.frame_labels = frame_labels
        self.char_path = char_path

    def make_reader(self):
        """Build a per-frame ground-truth reader. Call after timeline.play()."""
        import numpy as np
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(self.stage.GetPrimAtPath(self.char_path)),
                       Usd.PrimDefaultPredicate)
        skelq = cache.GetSkelQuery(self.skel)
        xf_cache = UsdGeom.XformCache()
        char_prim = self.stage.GetPrimAtPath(self.char_path)

        def read_gt(frame):
            tc = Usd.TimeCode(float(frame))
            xf_cache.SetTime(tc)
            root_world = xf_cache.GetLocalToWorldTransform(char_prim)
            rpos = root_world.ExtractTranslation()
            rq = root_world.ExtractRotationQuat()
            rquat = [rq.GetReal()] + [float(x) for x in rq.GetImaginary()]
            joints_w = None
            try:
                sx = skelq.ComputeJointSkelTransforms(tc)
                jw = np.empty((len(sx), 3), dtype=np.float32)
                for j, m in enumerate(sx):
                    p = (m * root_world).ExtractTranslation()
                    jw[j] = [p[0], p[1], p[2]]
                joints_w = jw
            except Exception:
                pass
            return [rpos[0], rpos[1], rpos[2]], rquat, joints_w

        return read_gt


def build_scene_and_bake(stage, sim_step, assets_root, fps=30.0, walk_speed=1.0,
                         idle_sec=3.0, yaw_offset=0.0, walk_in=None, chair=None,
                         walk_out=None, log=print):
    """Reference biped + motion library, bake the run animation, author the root
    path. Returns a HumanRun. `sim_step(n)` must pump SimulationApp.update()."""
    walk_in = _v2(walk_in or DEFAULT_WALK_IN)
    chair = Gf.Vec2d(*(chair or DEFAULT_CHAIR))
    walk_out = _v2(walk_out or DEFAULT_WALK_OUT)

    log("[human] referencing motion library + biped")
    ml = stage.DefinePrim("/World/HumanMotionLibrary", "Xform")
    ml.GetReferences().AddReference(assets_root + MOTION_LIB_REL)
    UsdGeom.Imageable(ml).MakeInvisible()
    stage.DefinePrim("/World/Characters", "Xform")
    p1 = stage.DefinePrim("/World/Characters/P1", "SkelRoot")
    p1.GetReferences().AddReference(BIPED)

    skel_prim = None
    for _ in range(2500):
        sim_step(1)
        skel_prim = next((p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Characters/P1"))
                          if p.GetTypeName() == "Skeleton"), None)
        if skel_prim and stage.GetPrimAtPath(CLIP_PATHS["walk"]).IsValid():
            break
    if not skel_prim:
        raise RuntimeError("biped skeleton / motion clips did not load")
    skel = UsdSkel.Skeleton(skel_prim)
    skel_joints = list(skel.GetJointsAttr().Get())
    n_joints = len(skel_joints)
    root_idx = skel_joints.index("Root") if "Root" in skel_joints else 0
    log(f"[human] {n_joints} joints")

    rest_mats = skel.GetRestTransformsAttr().Get()
    rest_trans = [Gf.Vec3f(m.ExtractTranslation()) for m in rest_mats]
    rest_scale = [Gf.Vec3h(Gf.Vec3f(Gf.Transform(m).GetScale())) for m in rest_mats]

    clips = {}
    for key, path in CLIP_PATHS.items():
        p = stage.GetPrimAtPath(path)
        anim = UsdSkel.Animation(p if p.IsA(UsdSkel.Animation)
                                 else next(c for c in Usd.PrimRange(p) if c.IsA(UsdSkel.Animation)))
        ts = anim.GetRotationsAttr().GetTimeSamples()
        cj = list(anim.GetJointsAttr().Get())
        jmap = [cj.index(j) if j in cj else -1 for j in skel_joints]
        clips[key] = dict(anim=anim, t0=ts[0], t1=ts[-1], jmap=jmap)

    tcps = stage.GetTimeCodesPerSecond() or 24.0

    def clip_rotations(key, clip_time):
        c = clips[key]
        ct = c["t0"] + (clip_time % max(1e-6, (c["t1"] - c["t0"])))
        src = c["anim"].GetRotationsAttr().Get(ct)
        jmap = c["jmap"]
        return [src[jmap[i]] if 0 <= jmap[i] < len(src) else Gf.Quatf(1.0)
                for i in range(n_joints)]

    # --- phase plan -------------------------------------------------------
    walk_in_len = polyline_length(walk_in)
    walk_out_len = polyline_length(walk_out)
    v = max(0.2, walk_speed)
    T_walk_in = walk_in_len / v
    T_walk_out = walk_out_len / v
    sit_total_s = (clips["sit"]["t1"] - clips["sit"]["t0"]) / tcps
    T_sitdown = sit_total_s * 0.30
    T_standup = sit_total_s * 0.30
    T_idle = max(0.5, idle_sec)
    phases = [
        ("enter", "walk", T_walk_in * 0.15),
        ("walk", "walk", T_walk_in * 0.85),
        ("sit", "sit", T_sitdown),
        ("idle", "idle_seated", T_idle),
        ("sit_to_stand", "standup", T_standup),
        ("walk", "walk_out", T_walk_out * 0.85),
        ("exit", "walk_out", T_walk_out * 0.15),
    ]
    log(f"[human] plan (~{sum(p[2] for p in phases):.1f}s @ {fps}fps): "
        + ", ".join(f"{p[0]}={p[2]:.1f}s" for p in phases))

    def smooth(t):  # smoothstep 0..1
        t = max(0.0, min(1.0, t))
        return t * t * (3 - 2 * t)

    baked_rot, baked_trans, frame_labels = [], [], []
    frame_rootpos, frame_target_heading, frame_rootz = [], [], []
    walk_in_s = walk_out_s = 0.0
    for (label, mode, dur) in phases:
        fcount = max(1, int(round(dur * fps)))
        for k in range(fcount):
            frac = k / fcount
            z_drop = 0.0
            if mode in ("walk", "walk_out"):
                if mode == "walk":
                    walk_in_s += v / fps
                    dist = min(walk_in_s, walk_in_len)
                    pos2, heading = sample_polyline(walk_in, dist)
                else:
                    walk_out_s += v / fps
                    dist = min(walk_out_s, walk_out_len)
                    pos2, heading = sample_polyline(walk_out, dist)
                # cadence locked to distance travelled -> no foot-slide / no
                # marching in place when the body is not advancing
                rots = clip_rotations("walk", dist * WALK_CLIP_TC_PER_M)
            elif mode in ("sit", "idle_seated", "standup"):
                pos2, heading = chair, SIT_HEADING_DEG
                if mode == "sit":
                    ct = frac * T_sitdown * tcps
                    z_drop = smooth(frac) * SEAT_DROP_M          # lower onto seat
                elif mode == "idle_seated":
                    ct = T_sitdown * tcps
                    z_drop = SEAT_DROP_M                          # stay seated
                else:  # standup
                    ct = (sit_total_s * 0.70 + frac * T_standup) * tcps
                    z_drop = (1.0 - smooth(frac)) * SEAT_DROP_M   # rise off seat
                rots = clip_rotations("sit", ct)
            else:
                pos2, heading = chair, SIT_HEADING_DEG
                rots = clip_rotations("idle", 0)
            baked_rot.append(Vt.QuatfArray(rots))
            baked_trans.append(Vt.Vec3fArray(list(rest_trans)))
            frame_labels.append(label)
            frame_rootpos.append((float(pos2[0]), float(pos2[1])))
            frame_target_heading.append(float(heading))
            frame_rootz.append(-z_drop)

    n_frames = len(baked_rot)

    # yaw: negate the heading (undo the up-righting ground reflection), then slew
    # toward the target so corners are turned gradually instead of snapped.
    def ang_norm(a):
        while a > 180:  a -= 360
        while a <= -180: a += 360
        return a
    frame_rootyaw = []
    cur = -frame_target_heading[0] + BIPED_FWD_OFFSET_DEG
    for f in range(n_frames):
        tgt = -frame_target_heading[f] + BIPED_FWD_OFFSET_DEG
        d = ang_norm(tgt - cur)
        d = max(-MAX_TURN_DEG_PER_FRAME, min(MAX_TURN_DEG_PER_FRAME, d))
        cur += d
        frame_rootyaw.append(cur)

    # --- author baked animation ------------------------------------------
    log("[human] baking SkelAnimation")
    baked = UsdSkel.Animation.Define(stage, "/World/Characters/P1/BakedAnim")
    baked.CreateJointsAttr(Vt.TokenArray(skel_joints))
    ra, ta, sa = baked.CreateRotationsAttr(), baked.CreateTranslationsAttr(), baked.CreateScalesAttr()
    bscale = Vt.Vec3hArray(rest_scale)
    for f in range(n_frames):
        tc = Usd.TimeCode(float(f))
        ra.Set(baked_rot[f], tc)
        ta.Set(baked_trans[f], tc)
        sa.Set(bscale, tc)
    UsdSkel.BindingAPI.Apply(skel_prim).CreateAnimationSourceRel().SetTargets([baked.GetPrim().GetPath()])

    # --- author root path (Y-up biped -> Z-up via constant RotateX(+90)) --
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Characters/P1"))
    xf.ClearXformOpOrder()
    top, rop, xup = xf.AddTranslateOp(), xf.AddRotateZOp(), xf.AddRotateXOp()
    xup.Set(90.0)
    for f in range(n_frames):
        top.Set(Gf.Vec3d(frame_rootpos[f][0], frame_rootpos[f][1], frame_rootz[f]), Usd.TimeCode(float(f)))
        rop.Set(float(frame_rootyaw[f] + yaw_offset), Usd.TimeCode(float(f)))

    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_frames - 1)
    stage.SetTimeCodesPerSecond(fps)
    return HumanRun(stage, skel_prim, skel, skel_joints, n_frames, frame_labels)
