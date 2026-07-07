#!/usr/bin/env python3
"""
xml_to_usd.py — Convert LAPRAS smart_room.xml to USD (.usda).

Generates a USD stage matching the A-Frame/Three.js scene:
  - Room floor + 4 walls (window/door openings cut as separate slab pieces)
  - Furniture (TV, ACs, table, chairs)
  - Sensors (small spheres) with all binding metadata preserved as USD
    custom attributes so the runtime extension can re-implement the JS
    update logic (updateSensors / updateChairs / updateACs).

Coordinate system mapping
-------------------------
XML:   x = left→right, y = floor→ceiling, z = top→bottom (depth)
USD:   Z-up (Isaac Sim / navmesh / People convention). We remap natively:
           USD.x = XML.x        (left→right, unchanged)
           USD.y = XML.z         (depth   — XML "top→bottom")
           USD.z = XML.y         (height  — XML "floor→ceiling")
       i.e. we swap the height and depth axes rather than rotating a root
       prim, so character facing directions stay clean in later checkpoints.
       upAxis = "Z", metersPerUnit = 1.0.

Usage
-----
    python xml_to_usd.py smart_room.xml smart_room.usda

Requires `usd-core` (pip install usd-core).  Inside Kit, `pxr` is already
available; you can also run this script with Kit's bundled Python.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
except ImportError:
    sys.stderr.write(
        "pxr (OpenUSD) not found. Install with `pip install usd-core`, or run "
        "this script using the Python bundled with Omniverse Kit.\n"
    )
    raise


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def hex_to_rgb(hex_str: str) -> Tuple[float, float, float]:
    """'#43b6f0' -> (0.262, 0.713, 0.941). Tolerates missing/short strings."""
    if not hex_str:
        return (0.5, 0.5, 0.5)
    s = hex_str.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0.5, 0.5, 0.5)
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (0.5, 0.5, 0.5)


def fattr(elem: ET.Element, name: str, default: Optional[float] = None) -> Optional[float]:
    """Read a float attribute; return default if absent or unparseable."""
    v = elem.get(name)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def sattr(elem: ET.Element, name: str, default: str = "") -> str:
    return elem.get(name, default) or default


# ---------------------------------------------------------------------------
# coordinate remap:  XML (x, height, depth)  ->  USD Z-up (x, depth, height)
# ---------------------------------------------------------------------------

def to_usd_point(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """XML point (x, y=height, z=depth) -> USD Z-up point (x, z, y)."""
    return (x, z, y)


def to_usd_size(sx: float, sy: float, sz: float) -> Tuple[float, float, float]:
    """XML box size (w, height, depth) -> USD Z-up size (w, depth, height)."""
    return (sx, sz, sy)


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def make_cube(
    stage: Usd.Stage,
    path: str,
    size: Tuple[float, float, float],
    center: Tuple[float, float, float],
    color: Tuple[float, float, float],
    collider: bool = False,
) -> UsdGeom.Cube:
    """Unit cube scaled to `size` and centered at `center`. Color via displayColor.

    `size`/`center` are given in XML coordinates (x, height, depth) and remapped
    to USD Z-up here, so callers never deal with the axis swap. When `collider`
    is set, a static collider (CollisionAPI, no rigid body) is applied.
    """
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(*to_usd_point(*center)))
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*to_usd_size(*size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def make_sphere(
    stage: Usd.Stage,
    path: str,
    radius: float,
    center: Tuple[float, float, float],
    color: Tuple[float, float, float],
) -> UsdGeom.Sphere:
    sph = UsdGeom.Sphere.Define(stage, path)
    sph.GetRadiusAttr().Set(radius)
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(*to_usd_point(*center)))
    sph.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return sph


def add_lighting(stage: Usd.Stage, room_w: float, room_d: float, wall_h: float) -> None:
    """Match the JS scene's ambient + directional sun setup."""
    lights = UsdGeom.Xform.Define(stage, "/World/Lights")

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(800.0)
    dome.CreateColorAttr(Gf.Vec3f(0.91, 0.94, 0.96))

    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(3000.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.94))
    sun.CreateAngleAttr(1.0)
    # A DistantLight emits along its local -Z. In a Z-up stage we tilt it down
    # from above: rotate -60° about X so the beam points down and forward.
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-60.0, 0.0, 30.0))


def add_physics_scene(stage: Usd.Stage) -> None:
    """A single UsdPhysics.Scene with Z-up gravity. Static colliders on the
    floor and walls (applied in make_cube) reference this scene implicitly."""
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)


def add_interior_camera(stage: Usd.Stage, room: dict) -> None:
    """A default camera standing inside the room, near the back wall at eye
    height, looking across the room (+Y = into the depth) toward the door.
    Without an interior camera the scene renders only the exterior white box."""
    w, d, h = room["w"], room["d"], room["h"]
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    # Position in XML coords (x, height, depth); remapped to Z-up by hand below.
    eye_xml = (w / 2.0, 1.6, 0.6)   # centered on X, 1.6 m up, 0.6 m into the room
    pos = to_usd_point(*eye_xml)
    xf = UsdGeom.Xformable(cam)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    # USD camera looks down local -Z with up = local +Y. Rotate +90° about X so
    # it looks along world +Y (across the room) with world +Z up.
    xf.AddRotateXOp().Set(90.0)
    cam.CreateFocalLengthAttr(18.0)          # wide-ish, to see the interior
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(24.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))


def add_radar_placeholder(stage: Usd.Stage, room: dict) -> None:
    """Empty /World/Radar Xform mounted on the RIGHT wall at eye height, aimed
    horizontally across the room (side view). This is the Checkpoint-3 mount:
    a single wall radar targeting the IWR6843/IWRL6432AOP profile.

    Wall choice (from smart_room.xml geometry): the right wall (x = room width)
    is the only wall with a fully clear 1.5 m band — the left wall has a window
    there plus the distance/light sensors, the back wall has the TV, and the
    front wall is the door (the entry itself). Aiming -X gives a side view of a
    person walking the depth axis and covers the door approach + both chair
    clusters. Reported to the user; may be vetoed.

    Pose is stored as USD Z-up: the mount sits just inside the right wall at
    z = 1.5 m and looks along world -X. Checkpoint 3 reads lapras:aimDir /
    lapras:mountHeight to build the OmniRadar orientation.
    """
    w, d, h = room["w"], room["d"], room["h"]
    mount_height = 1.5
    inset = 0.10  # sit just inside the wall so the sensor isn't embedded in it
    # XML coords are (x, height, depth); remapped to USD Z-up by to_usd_point.
    mount_xml = (w - inset, mount_height, d / 2.0)   # right wall, mid-depth
    radar = UsdGeom.Xform.Define(stage, "/World/Radar")
    xf = UsdGeom.Xformable(radar)
    xf.AddTranslateOp().Set(Gf.Vec3d(*to_usd_point(*mount_xml)))
    # We store only the mount position + a world-space boresight (lapras:aimDir).
    # Checkpoint 3 authors the actual OmniRadar orientation from aimDir, using the
    # RTX-radar sensor-frame convention (its forward axis differs from a camera's),
    # verified empirically — so we deliberately do NOT bake a guessed rotation here.
    prim = radar.GetPrim()
    prim.CreateAttribute("lapras:role", Sdf.ValueTypeNames.String).Set("radar_mount")
    prim.CreateAttribute("lapras:wall", Sdf.ValueTypeNames.String).Set("right")
    prim.CreateAttribute("lapras:mountHeight", Sdf.ValueTypeNames.Float).Set(mount_height)
    prim.CreateAttribute("lapras:aimDir", Sdf.ValueTypeNames.Float3).Set(
        Gf.Vec3f(-1.0, 0.0, 0.0))   # world-space boresight (into the room)


def build_room(stage: Usd.Stage, room_elem: ET.Element) -> dict:
    """Floor + 4 walls. Window/door openings are subtracted by splitting the wall
    into segments around the opening (left/right and top/bottom). USD has no
    boolean csg, so we approximate with multiple cubes — same approach the
    Three.js code uses with BoxGeometries."""
    w = fattr(room_elem, "width", 5.0)
    d = fattr(room_elem, "depth", 6.0)
    h = fattr(room_elem, "wallHeight", 2.8)
    t = fattr(room_elem, "wallThickness", 0.12)
    return {"w": w, "d": d, "h": h, "t": t}


def build_floor_and_ceiling(stage: Usd.Stage, room: dict) -> None:
    w, d, h, t = room["w"], room["d"], room["h"], room["t"]
    # Floor: thin slab at y=0
    make_cube(
        stage, "/World/Room/Floor",
        size=(w, 0.02, d),
        center=(w / 2.0, -0.01, d / 2.0),
        color=hex_to_rgb("#e4e9f0"),
        collider=True,
    )


def split_wall_with_openings(
    stage: Usd.Stage,
    wall_root: str,
    side: str,
    room: dict,
    openings: list,
) -> None:
    """Build a wall as up-to-9 box pieces around rectangular openings.

    For each opening we slice the wall horizontally (left/right of the opening)
    and vertically (below/above the opening). For zero openings we emit a
    single slab. Walls run along x for back/front and along z for left/right.
    """
    w, d, h, t = room["w"], room["d"], room["h"], room["t"]
    wall_color = hex_to_rgb("#d5dde8")

    if side == "back":
        axis_len = w; axis = "x"
        center_perp = (-t / 2.0, h / 2.0, None)  # y center fills later; z is the wall depth
        wall_y0, wall_y1 = 0.0, h
        wall_a0, wall_a1 = 0.0, w
        perp_center = 0.0  # z position center for the wall slab
        perp_size = t
    elif side == "front":
        axis_len = w; axis = "x"
        wall_a0, wall_a1 = 0.0, w
        perp_center = d
        perp_size = t
        wall_y0, wall_y1 = 0.0, h
    elif side == "left":
        axis_len = d; axis = "z"
        wall_a0, wall_a1 = 0.0, d
        perp_center = 0.0  # x position
        perp_size = t
        wall_y0, wall_y1 = 0.0, h
    elif side == "right":
        axis_len = d; axis = "z"
        wall_a0, wall_a1 = 0.0, d
        perp_center = w
        perp_size = t
        wall_y0, wall_y1 = 0.0, h
    else:
        raise ValueError(f"unknown wall side: {side}")

    # Collect opening rectangles in (a0,a1,y0,y1) along the wall axis.
    rects = []
    for op in openings:
        tag = op.tag.lower()
        if tag == "window":
            cz = fattr(op, "centerZ", 0.0)
            cx = fattr(op, "centerX", 0.0)
            ow = fattr(op, "width", 0.9)
            sill = fattr(op, "sillHeight", 0.75)
            top = fattr(op, "topHeight", 2.05)
            center_axis = cz if axis == "z" else cx
            rects.append((center_axis - ow / 2.0, center_axis + ow / 2.0, sill, top, "window", op))
        elif tag == "door":
            cx = fattr(op, "centerX", 0.0)
            cz = fattr(op, "centerZ", 0.0)
            ow = fattr(op, "width", 0.85)
            oh = fattr(op, "height", 2.0)
            center_axis = cx if axis == "x" else cz
            rects.append((center_axis - ow / 2.0, center_axis + ow / 2.0, 0.0, oh, "door", op))

    # Sort openings along the wall axis.
    rects.sort(key=lambda r: r[0])

    # Emit wall segments between/around openings.
    seg_idx = 0
    cursor = wall_a0
    for a0, a1, y0, y1, kind, op in rects:
        # Full-height slab to the left of the opening
        if a0 > cursor:
            _emit_wall_box(stage, wall_root, axis, cursor, a0, wall_y0, wall_y1,
                           perp_center, perp_size, wall_color, seg_idx)
            seg_idx += 1
        # Slab below the opening
        if y0 > wall_y0:
            _emit_wall_box(stage, wall_root, axis, a0, a1, wall_y0, y0,
                           perp_center, perp_size, wall_color, seg_idx)
            seg_idx += 1
        # Slab above the opening
        if y1 < wall_y1:
            _emit_wall_box(stage, wall_root, axis, a0, a1, y1, wall_y1,
                           perp_center, perp_size, wall_color, seg_idx)
            seg_idx += 1
        # Glass pane for windows
        if kind == "window":
            gc = hex_to_rgb(sattr(op, "glassColor", "#a8d4f0"))
            _emit_wall_box(stage, wall_root, axis, a0, a1, y0, y1,
                           perp_center, perp_size * 0.3, gc, seg_idx,
                           name_hint="Window")
            seg_idx += 1
        cursor = a1

    # Trailing slab
    if cursor < wall_a1:
        _emit_wall_box(stage, wall_root, axis, cursor, wall_a1, wall_y0, wall_y1,
                       perp_center, perp_size, wall_color, seg_idx)


def _emit_wall_box(stage, wall_root, axis, a0, a1, y0, y1,
                   perp_center, perp_size, color, seg_idx, name_hint="Seg"):
    if a1 <= a0 or y1 <= y0:
        return
    if axis == "x":
        size = (a1 - a0, y1 - y0, perp_size)
        center = ((a0 + a1) / 2.0, (y0 + y1) / 2.0, perp_center)
    else:  # z
        size = (perp_size, y1 - y0, a1 - a0)
        center = (perp_center, (y0 + y1) / 2.0, (a0 + a1) / 2.0)
    # Glass panes (thin window fill) are non-colliding; solid wall segments
    # get a static collider so characters/objects can't pass through.
    is_glass = name_hint == "Window"
    make_cube(stage, f"{wall_root}/{name_hint}_{seg_idx}", size, center, color,
              collider=not is_glass)


# ---------------------------------------------------------------------------
# furniture
# ---------------------------------------------------------------------------

def build_furniture(stage: Usd.Stage, furn_root: ET.Element, room: dict) -> None:
    UsdGeom.Xform.Define(stage, "/World/Furniture")

    # Find a table to use as the "face toward" target for chairs. Fall back to
    # the room center if no table is defined.
    table_center: Tuple[float, float] = (room["w"] / 2.0, room["d"] / 2.0)
    for item in furn_root.findall("item"):
        if sattr(item, "type") == "table":
            table_center = (fattr(item, "x", table_center[0]),
                            fattr(item, "z", table_center[1]))
            break

    chair_counter = 0
    for item in furn_root.findall("item"):
        ftype = sattr(item, "type")
        fid = sattr(item, "id", f"item-{chair_counter}").replace("-", "_")
        prim_path = f"/World/Furniture/{ftype}_{fid}"

        if ftype == "chair":
            chair_counter += 1
            _build_chair(stage, prim_path, item, room, table_center)
        elif ftype == "table":
            _build_table(stage, prim_path, item)
        elif ftype in ("tv", "ac"):
            _build_panel(stage, prim_path, item, ftype)
        else:
            _build_panel(stage, prim_path, item, ftype)


def _bev_to_world(item: ET.Element, room: dict) -> Tuple[float, float]:
    """Chairs use bevX/bevY percentage coords (0..100). Convert to (x, z) meters."""
    bx = fattr(item, "bevX", 50.0)
    by = fattr(item, "bevY", 50.0)
    x = (bx / 100.0) * room["w"]
    z = (by / 100.0) * room["d"]
    return x, z


def _build_chair(stage: Usd.Stage, prim_path: str, item: ET.Element,
                 room: dict, table_center: Tuple[float, float]) -> None:
    """Build a chair in its own local frame (seat at origin, back behind the
    sitter), then translate onto the floor and yaw it so the sitter faces the
    table. The child cubes are authored in XML-local coords and remapped to
    Z-up by make_cube, so after the swap the chair's "facing" is local +Y."""
    x, z = _bev_to_world(item, room)

    # Direction from the chair to the table, in the USD ground plane (X, Y=depth).
    # Snap to the nearest cardinal axis so chairs on the same side share the
    # same yaw. The chair's local facing is +Y (see docstring); a RotateZ(theta)
    # sends local +Y=(0,1) to (-sin theta, cos theta).
    dx = table_center[0] - x
    dz = table_center[1] - z
    if abs(dx) >= abs(dz):
        yaw_deg = -90.0 if dx >= 0 else 90.0   # face +X / -X
    else:
        yaw_deg = 0.0 if dz >= 0 else 180.0    # face +Y / -Y

    chair_xf = UsdGeom.Xform.Define(stage, prim_path)
    UsdGeom.Xformable(chair_xf).AddTranslateOp().Set(Gf.Vec3d(*to_usd_point(x, 0.0, z)))
    UsdGeom.Xformable(chair_xf).AddRotateZOp().Set(yaw_deg)

    color = hex_to_rgb("#6b7280")
    # Seat at local origin (sitting at y=0.45)
    make_cube(stage, f"{prim_path}/Seat",
              size=(0.45, 0.05, 0.45),
              center=(0.0, 0.45, 0.0),
              color=color)
    # Back behind sitter (local -z)
    make_cube(stage, f"{prim_path}/Back",
              size=(0.45, 0.55, 0.05),
              center=(0.0, 0.75, -0.20),
              color=color)

    prim = chair_xf.GetPrim()
    prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(sattr(item, "label"))
    prim.CreateAttribute("lapras:activityKey", Sdf.ValueTypeNames.String).Set(sattr(item, "activityKey"))
    prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("chair")


def _build_table(stage: Usd.Stage, prim_path: str, item: ET.Element) -> None:
    x = fattr(item, "x", 2.5)
    y = fattr(item, "y", 0.74)
    z = fattr(item, "z", 3.0)
    w = fattr(item, "width", 1.5)
    h = fattr(item, "height", 0.08)
    d = fattr(item, "depth", 3.0)
    color = hex_to_rgb(sattr(item, "color", "#8b6b4a"))
    leg_color = hex_to_rgb(sattr(item, "legColor", "#374151"))

    # Top
    make_cube(stage, f"{prim_path}/Top",
              size=(w, h, d), center=(x, y, z), color=color)
    # Four legs
    leg_h = y
    leg_s = 0.06
    for i, (sx, sz) in enumerate([
        (-w/2 + leg_s, -d/2 + leg_s),
        (w/2 - leg_s, -d/2 + leg_s),
        (-w/2 + leg_s, d/2 - leg_s),
        (w/2 - leg_s, d/2 - leg_s),
    ]):
        make_cube(stage, f"{prim_path}/Leg_{i}",
                  size=(leg_s, leg_h, leg_s),
                  center=(x + sx, leg_h / 2.0, z + sz),
                  color=leg_color)

    prim = stage.GetPrimAtPath(prim_path)
    prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(sattr(item, "label"))
    prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("table")


def _build_panel(stage: Usd.Stage, prim_path: str, item: ET.Element, ftype: str) -> None:
    """Generic box for TV and AC units (and unknown furniture types)."""
    x = fattr(item, "x", 2.5)
    y = fattr(item, "y", 1.35)
    z = fattr(item, "z", 0.18)
    w = fattr(item, "width", 1.0)
    h = fattr(item, "height", 0.5)
    d = fattr(item, "depth", 0.1)
    default_color = {"tv": "#2d3748", "ac": "#43b6f0"}.get(ftype, "#9aa4b2")
    color = hex_to_rgb(sattr(item, "color", default_color))

    make_cube(stage, f"{prim_path}/Body",
              size=(w, h, d), center=(x, y, z), color=color)
    prim = stage.GetPrimAtPath(prim_path)
    prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(sattr(item, "label"))
    prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set(ftype)
    # ACs need a tiltKey alias derived from their id; we don't have it in XML,
    # so the runtime extension can compute it from the id (ac-1 -> tilt_ac_1).
    prim.CreateAttribute("lapras:id", Sdf.ValueTypeNames.String).Set(sattr(item, "id"))


# ---------------------------------------------------------------------------
# sensors
# ---------------------------------------------------------------------------

SENSOR_RADIUS = {
    "dist":  0.05,
    "ir":    0.05,
    "light": 0.06,
    "temp":  0.06,
    "mot":   0.06,
}


def build_sensors(stage: Usd.Stage, sensors_root: ET.Element) -> None:
    UsdGeom.Xform.Define(stage, "/World/Sensors")
    for s in sensors_root.findall("sensor"):
        sid = sattr(s, "id", "sensor").replace("-", "_")
        kind = sattr(s, "kind", "dist")
        path = f"/World/Sensors/{kind}_{sid}"
        x = fattr(s, "x", 0.0); y = fattr(s, "y", 0.0); z = fattr(s, "z", 0.0)
        color = hex_to_rgb(sattr(s, "color", "#ef4444"))
        radius = SENSOR_RADIUS.get(kind, 0.05)

        make_sphere(stage, path, radius=radius, center=(x, y, z), color=color)

        prim = stage.GetPrimAtPath(path)
        # Preserve every binding field the JS code reads, so the Kit extension
        # can re-implement updateSensors() without re-parsing the XML.
        for key in ("id", "kind", "label", "bindingType", "sourceKey",
                    "thresholdSourceKey", "attrKey", "thresholdKey",
                    "missingPolicy", "activeValues"):
            v = s.get(key)
            if v is not None:
                prim.CreateAttribute(f"lapras:{key}", Sdf.ValueTypeNames.String).Set(v)
        for key in ("thresholdValue", "minValue", "maxValue"):
            v = fattr(s, key)
            if v is not None:
                prim.CreateAttribute(f"lapras:{key}", Sdf.ValueTypeNames.Float).Set(v)


# ---------------------------------------------------------------------------
# stream metadata
# ---------------------------------------------------------------------------

def attach_stream_metadata(stage: Usd.Stage, root_elem: ET.Element) -> None:
    """Put stream config + sample payload on the root prim as custom data so the
    runtime extension can read it without touching the XML file."""
    root_prim = stage.GetPrimAtPath("/World")
    stream = root_elem.find("stream")
    if stream is not None:
        root_prim.CreateAttribute("lapras:streamEndpoint", Sdf.ValueTypeNames.String).Set(
            sattr(stream, "endpoint", "/api/latest"))
        root_prim.CreateAttribute("lapras:pollIntervalMs", Sdf.ValueTypeNames.Int).Set(
            int(fattr(stream, "pollIntervalMs", 1000.0)))

    sample = root_elem.find("samplePayload")
    if sample is not None and sample.text:
        # Strip CDATA whitespace and validate JSON before storing.
        try:
            parsed = json.loads(sample.text.strip())
            root_prim.CreateAttribute("lapras:samplePayload", Sdf.ValueTypeNames.String).Set(
                json.dumps(parsed))
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"warning: samplePayload not valid JSON: {exc}\n")

    root_prim.CreateAttribute("lapras:roomName", Sdf.ValueTypeNames.String).Set(
        sattr(root_elem, "name", "Smart Room"))
    root_prim.CreateAttribute("lapras:roomDescription", Sdf.ValueTypeNames.String).Set(
        sattr(root_elem, "description", ""))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def convert(xml_path: Path, usd_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "smart-room":
        raise ValueError(f"expected <smart-room> root, got <{root.tag}>")

    room_elem = root.find("room")
    if room_elem is None:
        raise ValueError("missing <room> element")
    room = build_room(None, room_elem)  # stage not needed for dict

    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Default prim
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Room")

    add_physics_scene(stage)
    build_floor_and_ceiling(stage, room)
    add_lighting(stage, room["w"], room["d"], room["h"])
    add_interior_camera(stage, room)
    add_radar_placeholder(stage, room)

    # Walls (with openings)
    walls = root.find("walls")
    if walls is not None:
        for wall in walls.findall("wall"):
            side = sattr(wall, "side", "back")
            wid = sattr(wall, "id", f"wall-{side}").replace("-", "_")
            wall_root = f"/World/Room/Walls/{wid}"
            UsdGeom.Xform.Define(stage, wall_root)
            openings = [c for c in list(wall) if c.tag.lower() in ("window", "door")]
            split_wall_with_openings(stage, wall_root, side, room, openings)
            # Door metadata (for runtime open/close animation)
            for door in wall.findall("door"):
                door_prim = stage.GetPrimAtPath(wall_root).GetPrim()
                door_prim.CreateAttribute(
                    "lapras:doorSensorKey", Sdf.ValueTypeNames.String).Set(
                    sattr(door, "sensorKey", "door_status"))
                door_prim.CreateAttribute(
                    "lapras:doorOpenAngle", Sdf.ValueTypeNames.Float).Set(
                    float(fattr(door, "openAngle", 90.0)))

    # Furniture
    furn = root.find("furniture")
    if furn is not None:
        build_furniture(stage, furn, room)

    # Sensors
    sensors = root.find("sensors")
    if sensors is not None:
        build_sensors(stage, sensors)

    # Stream + sample payload metadata
    attach_stream_metadata(stage, root)

    stage.GetRootLayer().Save()
    print(f"wrote {usd_path}  ({usd_path.stat().st_size:,} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert smart_room.xml to USD")
    ap.add_argument("xml", type=Path, help="input smart_room.xml")
    ap.add_argument("usd", type=Path, help="output .usda or .usd path")
    args = ap.parse_args()

    if not args.xml.exists():
        sys.stderr.write(f"input not found: {args.xml}\n")
        return 1

    convert(args.xml, args.usd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
