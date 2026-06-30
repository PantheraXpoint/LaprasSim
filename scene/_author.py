#!/usr/bin/env python3
"""scene/_author.py — one-shot authoring tool for the LAPRAS smart room scene.

The .usda files under scene/ are the source of truth for the scene; hand-edit
them directly for normal changes (move a chair, retune a material color, etc.).
This script is kept in the repo so the scene can be reproduced from scratch
or extended programmatically when adding bulk structure (a new sensor kind,
new room layout, swapping out the chair prototype, etc.).

Layout produced
---------------
    scene/
      smart_room.usda            # root: sublayers + /World root attrs + camera
      layers/
        materials.usda           # UsdPreviewSurface materials under /World/Materials
        lights.usda              # Dome + sun under /World/Lights
        room_shell.usda          # Floor, ceiling, 4 walls (window/door cutouts)
        furniture.usda           # TV, 2 ACs, table, 11 chairs (chair instances reference a prototype)
        sensors.usda             # 20 sensors (instances reference a prototype per kind)

Coordinate system: meters, Y up, origin at the back-left floor corner.
    x = left → right (0..ROOM_W)
    z = back → front (0..ROOM_D)
    y = floor → ceiling (0..WALL_H)

Run with `python3 scene/_author.py` from anywhere.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Tuple

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCENE_DIR = Path(__file__).resolve().parent
LAYERS_DIR = SCENE_DIR / "layers"

# Room envelope (from the original smart_room.xml).
ROOM_W = 5.0
ROOM_D = 6.0
WALL_H = 2.8
WALL_T = 0.12

# Default interior camera (eye inside the room near the back-left ceiling
# corner, looking diagonally at the table).
CAM_EYE = (0.6, 2.3, 0.6)
CAM_TARGET = (2.5, 1.0, 3.0)
CAM_UP = (0.0, 1.0, 0.0)

# Material palette: (diffuseColor hex, roughness, metallic)
MATERIAL_PALETTE = {
    "floor":          ("#e4e9f0", 0.85, 0.0),
    "ceiling":        ("#eef2f7", 0.9,  0.0),
    "wall":           ("#d5dde8", 0.85, 0.0),
    "glass":          ("#a8d4f0", 0.15, 0.0),
    "table_top":      ("#8b6b4a", 0.6,  0.0),
    "table_leg":      ("#374151", 0.5,  0.2),
    "chair_seat":     ("#6b7280", 0.7,  0.0),
    "chair_leg":      ("#374151", 0.5,  0.2),
    "tv_body":        ("#2d3748", 0.4,  0.1),
    "ac_idle":        ("#43b6f0", 0.5,  0.05),
    "sensor_dist":    ("#ef4444", 0.4,  0.0),
    "sensor_ir":      ("#f472b6", 0.4,  0.0),
    "sensor_mot":     ("#eab308", 0.4,  0.0),
    "sensor_temp":    ("#dc2626", 0.4,  0.0),
    "sensor_light":   ("#facc15", 0.4,  0.0),
    "sensor_mount":   ("#1f2937", 0.5,  0.3),
    "sensor_lens":    ("#0b1220", 0.15, 0.1),   # dark glassy lens / IR eye
    "ac_grille":      ("#1f2937", 0.35, 0.2),
    "ac_vent":        ("#0f172a", 0.45, 0.3),
}

# Furniture: TV
TV_POS = (2.5, 1.35, 0.18)
TV_SIZE = (1.85, 1.05, 0.07)

# Furniture: ACs (id -> position)
AC_DEFS = [
    {"id": "ac-1", "label": "AC 1", "pos": (2.5, 2.62, 1.68)},
    {"id": "ac-2", "label": "AC 2", "pos": (2.5, 2.62, 3.48)},
]
AC_SIZE = (0.75, 0.22, 0.55)

# Furniture: table
TABLE_POS = (2.4, 0.74, 2.7)
TABLE_SIZE = (1.5, 0.08, 3.0)

# Furniture: chairs (id, bevX/bevY → world x/z, activityKey).
# Removed original chair-11 (right back corner) per spec; chair-11 is the
# front-center chair that was previously chair-12.
CHAIR_DEFS = [
    {"id": "chair-1",  "label": "Chair 1",  "bev": (25, 25), "activityKey": "activity_s1a"},
    {"id": "chair-2",  "label": "Chair 2",  "bev": (25, 35), "activityKey": "activity_s2a"},
    {"id": "chair-3",  "label": "Chair 3",  "bev": (25, 45), "activityKey": "activity_s3a"},
    {"id": "chair-4",  "label": "Chair 4",  "bev": (25, 55), "activityKey": "activity_s4a"},
    {"id": "chair-5",  "label": "Chair 5",  "bev": (25, 65), "activityKey": "activity_s5a"},
    {"id": "chair-6",  "label": "Chair 6",  "bev": (70, 68), "activityKey": "activity_s6a"},
    {"id": "chair-7",  "label": "Chair 7",  "bev": (70, 28), "activityKey": "activity_s7a"},
    {"id": "chair-8",  "label": "Chair 8",  "bev": (70, 38), "activityKey": "activity_s8a"},
    {"id": "chair-9",  "label": "Chair 9",  "bev": (70, 48), "activityKey": "activity_s9a"},
    {"id": "chair-10", "label": "Chair 10", "bev": (70, 58), "activityKey": "activity_s10a"},
    {"id": "chair-11", "label": "Chair 11", "bev": (50, 80), "activityKey": "activity_s11a"},
]

# Sensors (preserve every binding field present in the original XML).
SENSOR_DEFS = [
    # Distance sensors (left wall)
    {"id": "dist-1", "kind": "dist", "label": "Dist 1", "pos": (0.18, 1.50, 3.90),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "distance_1_cm",
                 "thresholdSourceKey": "distance_1_threshold_cm",
                 "attrKey": "distance_1_cm", "thresholdKey": "distance_1_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "dist-2", "kind": "dist", "label": "Dist 2", "pos": (0.18, 1.50, 3.30),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "distance_2_cm",
                 "thresholdSourceKey": "distance_2_threshold_cm",
                 "attrKey": "distance_2_cm", "thresholdKey": "distance_2_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "dist-3", "kind": "dist", "label": "Dist 3", "pos": (0.18, 1.50, 2.10),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "distance_3_cm",
                 "thresholdSourceKey": "distance_3_threshold_cm",
                 "attrKey": "distance_3_cm", "thresholdKey": "distance_3_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "dist-4", "kind": "dist", "label": "Dist 4", "pos": (0.18, 1.50, 1.50),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "distance_4_cm",
                 "thresholdSourceKey": "distance_4_threshold_cm",
                 "attrKey": "distance_4_cm", "thresholdKey": "distance_4_threshold_cm",
                 "missingPolicy": "unknown"}},

    # Light sensor (left wall, near window)
    {"id": "light-1", "kind": "light", "label": "Light", "pos": (0.18, 2.30, 2.70),
     "binding": {"bindingType": "threshold_gt", "sourceKey": "light_1",
                 "thresholdSourceKey": "light_1_indoor_threshold",
                 "attrKey": "light_1", "missingPolicy": "unknown"}},

    # Temperature sensor (back wall, right side)
    {"id": "temp-1", "kind": "temp", "label": "Temp", "pos": (4.0, 2.25, 0.23),
     "binding": {"bindingType": "outside_range", "sourceKey": "temperature_1",
                 "minValue": 22.0, "maxValue": 28.0,
                 "attrKey": "temperature_1", "missingPolicy": "unknown"}},

    # IR sensors (right wall)
    {"id": "ir-1", "kind": "ir", "label": "Ir 1", "pos": (4.82, 1.50, 4.08),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "infrared_1_cm",
                 "thresholdSourceKey": "infrared_1_threshold_cm",
                 "attrKey": "infrared_1_cm", "thresholdKey": "infrared_1_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "ir-2", "kind": "ir", "label": "Ir 2", "pos": (4.82, 1.50, 3.48),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "infrared_2_cm",
                 "thresholdSourceKey": "infrared_2_threshold_cm",
                 "attrKey": "infrared_2_cm", "thresholdKey": "infrared_2_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "ir-3", "kind": "ir", "label": "Ir 3", "pos": (4.82, 1.50, 2.28),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "infrared_3_cm",
                 "thresholdSourceKey": "infrared_3_threshold_cm",
                 "attrKey": "infrared_3_cm", "thresholdKey": "infrared_3_threshold_cm",
                 "missingPolicy": "unknown"}},
    {"id": "ir-4", "kind": "ir", "label": "Ir 4", "pos": (4.82, 1.50, 1.68),
     "binding": {"bindingType": "threshold_lt", "sourceKey": "infrared_4_cm",
                 "thresholdSourceKey": "infrared_4_threshold_cm",
                 "attrKey": "infrared_4_cm", "thresholdKey": "infrared_4_threshold_cm",
                 "missingPolicy": "unknown"}},

    # Motion sensors (ceiling PIR; all share motion_status)
    {"id": "mot-1",  "kind": "mot", "label": "Mot 1",  "pos": (4.82, 2.74, 0.42),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-2",  "kind": "mot", "label": "Mot 2",  "pos": (0.18, 2.74, 1.50),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-3",  "kind": "mot", "label": "Mot 3",  "pos": (0.18, 2.74, 2.70),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-4",  "kind": "mot", "label": "Mot 4",  "pos": (0.18, 2.74, 3.90),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-5",  "kind": "mot", "label": "Mot 5",  "pos": (3.90, 2.74, 1.68),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-6",  "kind": "mot", "label": "Mot 6",  "pos": (3.90, 2.74, 2.88),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-7",  "kind": "mot", "label": "Mot 7",  "pos": (3.90, 2.74, 4.08),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-8",  "kind": "mot", "label": "Mot 8",  "pos": (0.18, 2.74, 5.70),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-9",  "kind": "mot", "label": "Mot 9",  "pos": (1.25, 2.74, 5.82),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
    {"id": "mot-10", "kind": "mot", "label": "Mot 10", "pos": (3.25, 2.74, 5.82),
     "binding": {"bindingType": "binary", "sourceKey": "motion_status",
                 "attrKey": "motion_status", "missingPolicy": "unknown"}},
]

# Per-kind sensor geometry lives in _build_sensor_prototype.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hex_to_rgb(h: str) -> Tuple[float, float, float]:
    s = h.lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _new_stage(path: Path) -> Usd.Stage:
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def _bind_material(prim: Usd.Prim, mat_path: str) -> None:
    rel = prim.CreateRelationship("material:binding")
    rel.SetTargets([Sdf.Path(mat_path)])


def _make_cube_xformed(stage: Usd.Stage, path: str,
                       size: Tuple[float, float, float],
                       center: Tuple[float, float, float],
                       material_path: str) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*size))
    _bind_material(cube.GetPrim(), material_path)
    return cube


def _bev_to_world(bev: Tuple[float, float]) -> Tuple[float, float]:
    return (bev[0] / 100.0 * ROOM_W, bev[1] / 100.0 * ROOM_D)


def _add_cylinder(stage: Usd.Stage, path: str, axis: str,
                  radius: float, height: float,
                  center: Tuple[float, float, float],
                  material_path: str) -> UsdGeom.Cylinder:
    c = UsdGeom.Cylinder.Define(stage, path)
    c.GetAxisAttr().Set(getattr(UsdGeom.Tokens, axis.lower()))
    c.GetRadiusAttr().Set(radius)
    c.GetHeightAttr().Set(height)
    UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*center))
    _bind_material(c.GetPrim(), material_path)
    return c


def _add_sphere(stage: Usd.Stage, path: str, radius: float,
                center: Tuple[float, float, float],
                material_path: str) -> UsdGeom.Sphere:
    s = UsdGeom.Sphere.Define(stage, path)
    s.GetRadiusAttr().Set(radius)
    UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(*center))
    _bind_material(s.GetPrim(), material_path)
    return s


def _add_mount_disc(stage: Usd.Stage, parent_path: str, radius: float,
                    height: float = 0.010, y: float = -0.012) -> None:
    """Small mount plate so the sensor reads as a mounted device, not a
    floating shape. Placed just below the device body."""
    _add_cylinder(stage, f"{parent_path}/Mount", "y", radius, height,
                  (0.0, y, 0.0), "/World/Materials/sensor_mount")


# ---------------------------------------------------------------------------
# materials.usda
# ---------------------------------------------------------------------------

def build_materials() -> None:
    stage = _new_stage(LAYERS_DIR / "materials.usda")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Materials")

    for name, (hex_color, roughness, metallic) in MATERIAL_PALETTE.items():
        mat_path = f"/World/Materials/{name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*hex_to_rgb(hex_color)))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if name == "glass":
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.4)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# lights.usda
# ---------------------------------------------------------------------------

def build_lights() -> None:
    stage = _new_stage(LAYERS_DIR / "lights.usda")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Lights")

    # Brighter ambient dome for general scene fill.
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(3000.0)
    dome.CreateColorAttr(Gf.Vec3f(0.91, 0.94, 0.96))

    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(8000.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.94))
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-55.0, 30.0, 0.0))

    # Two rect "ceiling panel" lights inside the room pointing straight down.
    # Rect lights emit from the +Y face by default; rotate -90 around X so
    # the emitting face points down.
    panel_positions = [
        ("CeilingPanel_Front", (ROOM_W * 0.5, WALL_H - 0.05, ROOM_D * 0.30)),
        ("CeilingPanel_Back",  (ROOM_W * 0.5, WALL_H - 0.05, ROOM_D * 0.70)),
    ]
    for name, pos in panel_positions:
        rect = UsdLux.RectLight.Define(stage, f"/World/Lights/{name}")
        rect.CreateIntensityAttr(12000.0)
        rect.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.92))
        rect.CreateWidthAttr(1.6)
        rect.CreateHeightAttr(1.0)
        # Avoid the lights being visible as bright rectangles in the render.
        rect.GetPrim().CreateAttribute(
            "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        xf = UsdGeom.Xformable(rect)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddRotateXOp().Set(-90.0)

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# room_shell.usda — floor, ceiling, 4 walls (with window/door cutouts)
# ---------------------------------------------------------------------------

def _emit_wall_box(stage, wall_root, axis, a0, a1, y0, y1,
                   perp_center, perp_size, material_path, seg_idx,
                   name_hint="Seg"):
    if a1 <= a0 or y1 <= y0:
        return
    if axis == "x":
        size = (a1 - a0, y1 - y0, perp_size)
        center = ((a0 + a1) / 2.0, (y0 + y1) / 2.0, perp_center)
    else:  # z
        size = (perp_size, y1 - y0, a1 - a0)
        center = (perp_center, (y0 + y1) / 2.0, (a0 + a1) / 2.0)
    _make_cube_xformed(stage, f"{wall_root}/{name_hint}_{seg_idx}",
                       size, center, material_path)


def _wall_with_openings(stage, wall_root, side, openings):
    """Build a wall as box segments around rectangular openings."""
    if side == "back":
        axis = "x"; wall_a0, wall_a1 = 0.0, ROOM_W
        perp_center = 0.0; perp_size = WALL_T
    elif side == "front":
        axis = "x"; wall_a0, wall_a1 = 0.0, ROOM_W
        perp_center = ROOM_D; perp_size = WALL_T
    elif side == "left":
        axis = "z"; wall_a0, wall_a1 = 0.0, ROOM_D
        perp_center = 0.0; perp_size = WALL_T
    elif side == "right":
        axis = "z"; wall_a0, wall_a1 = 0.0, ROOM_D
        perp_center = ROOM_W; perp_size = WALL_T
    else:
        raise ValueError(side)

    rects = sorted(openings, key=lambda r: r["a0"])
    cursor = wall_a0
    seg = 0
    for op in rects:
        a0, a1, y0, y1, kind = op["a0"], op["a1"], op["y0"], op["y1"], op["kind"]
        # Left of opening (full height)
        if a0 > cursor:
            _emit_wall_box(stage, wall_root, axis, cursor, a0, 0.0, WALL_H,
                           perp_center, perp_size, "/World/Materials/wall", seg)
            seg += 1
        # Below opening
        if y0 > 0.0:
            _emit_wall_box(stage, wall_root, axis, a0, a1, 0.0, y0,
                           perp_center, perp_size, "/World/Materials/wall", seg)
            seg += 1
        # Above opening
        if y1 < WALL_H:
            _emit_wall_box(stage, wall_root, axis, a0, a1, y1, WALL_H,
                           perp_center, perp_size, "/World/Materials/wall", seg)
            seg += 1
        # Glass pane for windows
        if kind == "window":
            _emit_wall_box(stage, wall_root, axis, a0, a1, y0, y1,
                           perp_center, perp_size * 0.3,
                           "/World/Materials/glass", seg, name_hint="Window")
            seg += 1
        cursor = a1
    if cursor < wall_a1:
        _emit_wall_box(stage, wall_root, axis, cursor, wall_a1, 0.0, WALL_H,
                       perp_center, perp_size, "/World/Materials/wall", seg)


def build_room_shell() -> None:
    stage = _new_stage(LAYERS_DIR / "room_shell.usda")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Room")

    # Floor (thin slab at y=0).
    _make_cube_xformed(stage, "/World/Room/Floor",
                       size=(ROOM_W, 0.02, ROOM_D),
                       center=(ROOM_W / 2.0, -0.01, ROOM_D / 2.0),
                       material_path="/World/Materials/floor")

    # Ceiling at y = WALL_H.
    _make_cube_xformed(stage, "/World/Room/Ceiling",
                       size=(ROOM_W, 0.02, ROOM_D),
                       center=(ROOM_W / 2.0, WALL_H + 0.01, ROOM_D / 2.0),
                       material_path="/World/Materials/ceiling")

    # Walls.
    UsdGeom.Xform.Define(stage, "/World/Room/Walls")

    # Back wall (z=0) — no openings.
    UsdGeom.Xform.Define(stage, "/World/Room/Walls/wall_back")
    _wall_with_openings(stage, "/World/Room/Walls/wall_back", "back", [])

    # Left wall (x=0) — one window at z=2.7 (sill 0.75, top 2.05, width 0.96).
    UsdGeom.Xform.Define(stage, "/World/Room/Walls/wall_left")
    win_w = 0.96
    win_cz = 2.7
    win = {"a0": win_cz - win_w / 2, "a1": win_cz + win_w / 2,
           "y0": 0.75, "y1": 2.05, "kind": "window"}
    _wall_with_openings(stage, "/World/Room/Walls/wall_left", "left", [win])
    # Window metadata (for any future runtime use).
    wall_prim = stage.GetPrimAtPath("/World/Room/Walls/wall_left")
    wall_prim.CreateAttribute("lapras:windowSensorKey",
                              Sdf.ValueTypeNames.String).Set("light_1")

    # Right wall (x=ROOM_W) — no openings.
    UsdGeom.Xform.Define(stage, "/World/Room/Walls/wall_right")
    _wall_with_openings(stage, "/World/Room/Walls/wall_right", "right", [])

    # Front wall (z=ROOM_D) — door at x=4.5, width=0.85, height=2.0.
    UsdGeom.Xform.Define(stage, "/World/Room/Walls/wall_front")
    door_w = 0.85
    door_cx = 4.5
    door = {"a0": door_cx - door_w / 2, "a1": door_cx + door_w / 2,
            "y0": 0.0, "y1": 2.0, "kind": "door"}
    _wall_with_openings(stage, "/World/Room/Walls/wall_front", "front", [door])
    wall_prim = stage.GetPrimAtPath("/World/Room/Walls/wall_front")
    wall_prim.CreateAttribute("lapras:doorSensorKey",
                              Sdf.ValueTypeNames.String).Set("door_status")
    wall_prim.CreateAttribute("lapras:doorOpenAngle",
                              Sdf.ValueTypeNames.Float).Set(90.0)

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# furniture.usda
# ---------------------------------------------------------------------------

def _build_chair_prototype(stage: Usd.Stage, proto_path: str) -> None:
    """Chair authored at the origin facing +Z (sitter facing +Z, back at -Z).
    Seat (box) + back (box) + 4 cylindrical legs.
    """
    chair = UsdGeom.Xform.Define(stage, proto_path)
    # Seat — box 0.45 x 0.05 x 0.45 at y=0.45.
    _make_cube_xformed(stage, f"{proto_path}/Seat",
                       size=(0.45, 0.05, 0.45),
                       center=(0.0, 0.45, 0.0),
                       material_path="/World/Materials/chair_seat")
    # Back — thin slab behind the sitter (local -Z).
    _make_cube_xformed(stage, f"{proto_path}/Back",
                       size=(0.45, 0.55, 0.05),
                       center=(0.0, 0.75, -0.20),
                       material_path="/World/Materials/chair_seat")
    # 4 cylindrical legs, axis = Y, length 0.42, radius 0.025.
    leg_radius = 0.025
    leg_height = 0.42
    leg_y = leg_height / 2.0
    offsets = [(-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)]
    for i, (dx, dz) in enumerate(offsets):
        leg = UsdGeom.Cylinder.Define(stage, f"{proto_path}/Leg_{i}")
        leg.GetAxisAttr().Set(UsdGeom.Tokens.y)
        leg.GetHeightAttr().Set(leg_height)
        leg.GetRadiusAttr().Set(leg_radius)
        UsdGeom.Xformable(leg).AddTranslateOp().Set(Gf.Vec3d(dx, leg_y, dz))
        _bind_material(leg.GetPrim(), "/World/Materials/chair_leg")


def _build_ac_prototype(stage: Usd.Stage, proto_path: str) -> None:
    """Split-unit AC built from primitives. Layout (local coords, origin at
    AC center):

      - Body:      wider upper slab, the main housing
      - Base:      slightly narrower lower slab — gives the bottom taper
      - Slat_*:    a few thin horizontal grille slats on the front face
      - VentFlap:  thin angled plane at the bottom front (runtime tilts this
                   prim around X based on tilt_ac_N).

    Overall envelope matches the original AC_SIZE so the instance world
    positions don't need to change.
    """
    UsdGeom.Xform.Define(stage, proto_path)
    body_w, body_h, body_d = AC_SIZE  # (0.75, 0.22, 0.55)

    upper_h = 0.16
    lower_h = body_h - upper_h  # 0.06
    upper_y = (body_h / 2.0) - (upper_h / 2.0)         # +0.03
    lower_y = -(body_h / 2.0) + (lower_h / 2.0)        # -0.08

    # Main upper housing.
    _make_cube_xformed(stage, f"{proto_path}/Body",
                       size=(body_w, upper_h, body_d),
                       center=(0.0, upper_y, 0.0),
                       material_path="/World/Materials/ac_idle")

    # Tapered lower section (slightly narrower in x and z).
    _make_cube_xformed(stage, f"{proto_path}/Base",
                       size=(body_w - 0.05, lower_h, body_d - 0.05),
                       center=(0.0, lower_y, 0.0),
                       material_path="/World/Materials/ac_idle")

    # Front grille slats — four thin horizontal slats just in front of the
    # main housing.
    front_z = body_d / 2.0 + 0.005
    for i, slat_y in enumerate((-0.04, -0.018, 0.004, 0.026)):
        _make_cube_xformed(stage, f"{proto_path}/Slat_{i}",
                           size=(body_w - 0.10, 0.010, 0.006),
                           center=(0.0, slat_y, front_z),
                           material_path="/World/Materials/ac_grille")

    # Vent flap: an angled thin plane at the bottom front. Authored as a
    # nested Xform so runtime can mutate just the rotateX op to drive tilt.
    flap_xf = UsdGeom.Xform.Define(stage, f"{proto_path}/VentFlap")
    UsdGeom.Xformable(flap_xf).AddTranslateOp().Set(
        Gf.Vec3d(0.0, -(body_h / 2.0) + 0.015, front_z - 0.025))
    UsdGeom.Xformable(flap_xf).AddRotateXOp().Set(-30.0)
    _make_cube_xformed(stage, f"{proto_path}/VentFlap/Plate",
                       size=(body_w - 0.10, 0.005, 0.070),
                       center=(0.0, 0.0, 0.0),
                       material_path="/World/Materials/ac_vent")


def _table(stage: Usd.Stage) -> None:
    x, y, z = TABLE_POS
    w, h, d = TABLE_SIZE
    table_path = "/World/Furniture/table_table_1"
    UsdGeom.Xform.Define(stage, table_path)
    _make_cube_xformed(stage, f"{table_path}/Top",
                       size=(w, h, d), center=(x, y, z),
                       material_path="/World/Materials/table_top")
    # 4 legs (cubes; small offsets from the corners).
    leg_size = 0.06
    for i, (sx, sz) in enumerate([(-w/2 + leg_size, -d/2 + leg_size),
                                  (w/2 - leg_size, -d/2 + leg_size),
                                  (-w/2 + leg_size, d/2 - leg_size),
                                  (w/2 - leg_size, d/2 - leg_size)]):
        _make_cube_xformed(stage, f"{table_path}/Leg_{i}",
                           size=(leg_size, y, leg_size),
                           center=(x + sx, y / 2.0, z + sz),
                           material_path="/World/Materials/table_leg")
    p = stage.GetPrimAtPath(table_path)
    p.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set("Meeting Table")
    p.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("table")


def _tv(stage: Usd.Stage) -> None:
    path = "/World/Furniture/tv_tv_1"
    UsdGeom.Xform.Define(stage, path)
    _make_cube_xformed(stage, f"{path}/Body",
                       size=TV_SIZE, center=TV_POS,
                       material_path="/World/Materials/tv_body")
    p = stage.GetPrimAtPath(path)
    p.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set("TV")
    p.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("tv")
    p.CreateAttribute("lapras:id", Sdf.ValueTypeNames.String).Set("tv-1")


def _chair_yaw_deg(world_xz: Tuple[float, float]) -> float:
    """Classify the chair by which side of the table footprint it sits on, so
    every chair on the same side shares the same cardinal yaw.

      x left of table  -> +90  (face +x toward table)
      x right of table -> -90  (face -x toward table)
      z in front of table (larger z) -> 180 (face -z toward table)
      otherwise (behind table) -> 0
    """
    x, z = world_xz
    tx, _, tz = TABLE_POS
    tw, _, td = TABLE_SIZE
    half_w = tw / 2.0
    half_d = td / 2.0
    if x < tx - half_w:
        return 90.0
    if x > tx + half_w:
        return -90.0
    if z > tz + half_d:
        return 180.0
    return 0.0


def build_furniture() -> None:
    """furniture.usda — TV, ACs, table, 11 chair instances.

    Traversal: /World/Furniture/chair_chair_N for chairs, /World/Furniture/ac_ac_N for ACs.
    Geometry lives under /World/Furniture/_Prototypes/{Chair,AC} and is reused
    via internal references; per-instance lapras:* attrs sit on the instance prim.
    """
    stage = _new_stage(LAYERS_DIR / "furniture.usda")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Furniture")

    # Prototypes (in the same layer; referenced internally).
    UsdGeom.Xform.Define(stage, "/World/Furniture/_Prototypes")
    _build_chair_prototype(stage, "/World/Furniture/_Prototypes/Chair")
    _build_ac_prototype(stage, "/World/Furniture/_Prototypes/AC")

    # Statics.
    _tv(stage)
    _table(stage)

    # AC instances.
    for ac in AC_DEFS:
        fid = ac["id"].replace("-", "_")
        path = f"/World/Furniture/ac_{fid}"
        xf = UsdGeom.Xform.Define(stage, path)
        xf.GetPrim().GetReferences().AddInternalReference(
            Sdf.Path("/World/Furniture/_Prototypes/AC"))
        UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(*ac["pos"]))
        prim = xf.GetPrim()
        prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(ac["label"])
        prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("ac")
        prim.CreateAttribute("lapras:id", Sdf.ValueTypeNames.String).Set(ac["id"])

    # Chair instances.
    for ch in CHAIR_DEFS:
        fid = ch["id"].replace("-", "_")
        path = f"/World/Furniture/chair_{fid}"
        x, z = _bev_to_world(ch["bev"])
        yaw = _chair_yaw_deg((x, z))
        xf = UsdGeom.Xform.Define(stage, path)
        xf.GetPrim().GetReferences().AddInternalReference(
            Sdf.Path("/World/Furniture/_Prototypes/Chair"))
        UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(x, 0.0, z))
        UsdGeom.Xformable(xf).AddRotateYOp().Set(yaw)
        prim = xf.GetPrim()
        prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(ch["label"])
        prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set("chair")
        prim.CreateAttribute("lapras:id", Sdf.ValueTypeNames.String).Set(ch["id"])
        prim.CreateAttribute("lapras:activityKey",
                             Sdf.ValueTypeNames.String).Set(ch["activityKey"])

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# sensors.usda
# ---------------------------------------------------------------------------

def _build_sensor_prototype(stage: Usd.Stage, proto_path: str, kind: str) -> None:
    """Kind-specific device geometry, all rooted at the origin with a small
    mount plate just below. Total footprint is a few cm. World-position is
    the device body center; instances translate the whole prototype.

    Convention: device body sits at/around y=0; mount plate is slightly
    negative y.
    """
    UsdGeom.Xform.Define(stage, proto_path)

    if kind == "dist":
        # Ultrasonic/ToF: cylinder body + spherical lens on the emitting face.
        _add_mount_disc(stage, proto_path, radius=0.060)
        _add_cylinder(stage, f"{proto_path}/Body", "y",
                      radius=0.035, height=0.025, center=(0.0, 0.0, 0.0),
                      material_path="/World/Materials/sensor_dist")
        _add_sphere(stage, f"{proto_path}/Lens", radius=0.022,
                    center=(0.0, 0.025, 0.0),
                    material_path="/World/Materials/sensor_lens")

    elif kind == "ir":
        # Break-beam: flat rectangular module + small dark eye on the front face.
        _add_mount_disc(stage, proto_path, radius=0.062)
        _make_cube_xformed(stage, f"{proto_path}/Body",
                           size=(0.100, 0.030, 0.050),
                           center=(0.0, 0.005, 0.0),
                           material_path="/World/Materials/sensor_ir")
        _add_sphere(stage, f"{proto_path}/Eye", radius=0.014,
                    center=(0.0, 0.005, 0.025),
                    material_path="/World/Materials/sensor_lens")

    elif kind == "mot":
        # Ceiling PIR: short cylindrical base + rounded dome.
        _add_mount_disc(stage, proto_path, radius=0.080, y=-0.020)
        _add_cylinder(stage, f"{proto_path}/Base", "y",
                      radius=0.055, height=0.014, center=(0.0, -0.007, 0.0),
                      material_path="/World/Materials/sensor_mot")
        _add_sphere(stage, f"{proto_path}/Dome", radius=0.045,
                    center=(0.0, 0.000, 0.0),
                    material_path="/World/Materials/sensor_mot")

    elif kind == "light":
        # Photodiode: thin disc with a smaller active area centered on top.
        _add_mount_disc(stage, proto_path, radius=0.060)
        _add_cylinder(stage, f"{proto_path}/Disc", "y",
                      radius=0.050, height=0.008, center=(0.0, 0.0, 0.0),
                      material_path="/World/Materials/sensor_light")
        _add_cylinder(stage, f"{proto_path}/Sensor", "y",
                      radius=0.018, height=0.002,
                      center=(0.0, 0.005, 0.0),
                      material_path="/World/Materials/sensor_lens")

    elif kind == "temp":
        # Thermistor module: small rounded box body + thin probe out the front.
        _add_mount_disc(stage, proto_path, radius=0.050)
        _make_cube_xformed(stage, f"{proto_path}/Body",
                           size=(0.050, 0.040, 0.050),
                           center=(0.0, 0.010, 0.0),
                           material_path="/World/Materials/sensor_temp")
        _add_cylinder(stage, f"{proto_path}/Probe", "z",
                      radius=0.004, height=0.045,
                      center=(0.0, 0.010, 0.047),
                      material_path="/World/Materials/sensor_mount")

    else:
        raise ValueError(f"unknown sensor kind: {kind}")


def build_sensors() -> None:
    """sensors.usda — 20 sensor instances across 5 kinds (dist/ir/light/temp/mot).

    Traversal: /World/Sensors/{kind}_{id_with_underscores}. Each instance prim
    carries every lapras:* binding field from the original XML; the marker
    geometry lives in /World/Sensors/_Prototypes/{kind}/Marker and reuses one
    material per kind via internal reference.
    """
    stage = _new_stage(LAYERS_DIR / "sensors.usda")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Sensors")

    UsdGeom.Xform.Define(stage, "/World/Sensors/_Prototypes")
    for kind in ("dist", "ir", "mot", "light", "temp"):
        _build_sensor_prototype(stage, f"/World/Sensors/_Prototypes/{kind}", kind)

    for s in SENSOR_DEFS:
        sid = s["id"].replace("-", "_")
        kind = s["kind"]
        path = f"/World/Sensors/{kind}_{sid}"
        xf = UsdGeom.Xform.Define(stage, path)
        xf.GetPrim().GetReferences().AddInternalReference(
            Sdf.Path(f"/World/Sensors/_Prototypes/{kind}"))
        UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(*s["pos"]))
        prim = xf.GetPrim()
        prim.CreateAttribute("lapras:id", Sdf.ValueTypeNames.String).Set(s["id"])
        prim.CreateAttribute("lapras:kind", Sdf.ValueTypeNames.String).Set(kind)
        prim.CreateAttribute("lapras:label", Sdf.ValueTypeNames.String).Set(s["label"])
        for k, v in s["binding"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                prim.CreateAttribute(f"lapras:{k}",
                                     Sdf.ValueTypeNames.Float).Set(float(v))
            else:
                prim.CreateAttribute(f"lapras:{k}",
                                     Sdf.ValueTypeNames.String).Set(str(v))

    stage.GetRootLayer().Save()


# ---------------------------------------------------------------------------
# smart_room.usda (root layer with sublayers, root attrs, camera)
# ---------------------------------------------------------------------------

def _sample_payload_json() -> str:
    """A representative /api/latest payload covering every sourceKey and
    activityKey referenced in the scene. Used for offline visual testing."""
    payload = {
        "state": {
            "power": "off",
            "proximity_status": "far",
            "motion_status": "no_motion",
            "activity_status": "idle",
            "activity_detected": "false",
            "light_status": "dim",
            "temperature_status": "normal",
            "door_status": "closed",
            "preset_mode": "off",
            "light_power": 0,
            "aircon_power": "off",
        },
        "sensors": {
            "light_1": {"value": 109.52, "unit": "lux",
                        "metadata": {"light_status": "indoor_light",
                                     "sunlight_threshold": 1000.0,
                                     "indoor_threshold": 10.0}},
            "temperature_1": {"value": 24.4, "unit": "C",
                              "metadata": {"temperature_status": "normal",
                                           "hot_threshold": 28.0,
                                           "cold_threshold": 22.0}},
        },
        # Flattened keys used by the bindings (matches the /api/latest contract
        # that the existing Python service exposes).
        "flat": {
            # IR sensors
            **{f"infrared_{i}_cm": 150 for i in range(1, 5)},
            **{f"infrared_{i}_threshold_cm": 149 for i in range(1, 5)},
            # Distance sensors
            **{f"distance_{i}_cm": 130 for i in range(1, 5)},
            **{f"distance_{i}_threshold_cm": 129 for i in range(1, 5)},
            # Light
            "light_1": 109.52,
            "light_1_indoor_threshold": 10.0,
            # Temperature
            "temperature_1": 24.4,
            # Motion (shared by all motion sensors)
            "motion_status": "no_motion",
            # AC tilt (derived from id by the runtime)
            "tilt_ac_1": 0,
            "tilt_ac_2": 0,
            # Chair activities — one per chair
            **{f"activity_s{i}a": "empty" for i in range(1, 12)},
        },
    }
    return json.dumps(payload, indent=2)


def build_root() -> None:
    root_path = SCENE_DIR / "smart_room.usda"
    stage = _new_stage(root_path)
    root_layer = stage.GetRootLayer()
    # Strongest → weakest. Materials must compose first so subsequent layers
    # can bind to them; lights last is fine (they don't reference materials).
    root_layer.subLayerPaths = [
        "./layers/materials.usda",
        "./layers/room_shell.usda",
        "./layers/furniture.usda",
        "./layers/sensors.usda",
        "./layers/lights.usda",
    ]

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    prim = world.GetPrim()
    # MQTT broker that publishes virtual/+/to/context/updateContext messages.
    # lapras.stream subscribes to this directly (no HTTP middleman).
    prim.CreateAttribute("lapras:mqttBroker",
                         Sdf.ValueTypeNames.String).Set("143.248.55.82")
    prim.CreateAttribute("lapras:mqttPort",
                         Sdf.ValueTypeNames.Int).Set(1883)
    prim.CreateAttribute("lapras:mqttTopic",
                         Sdf.ValueTypeNames.String).Set("virtual/+/to/context/updateContext")
    prim.CreateAttribute("lapras:roomName",
                         Sdf.ValueTypeNames.String).Set("N1 Lab Room")
    prim.CreateAttribute("lapras:roomDescription",
                         Sdf.ValueTypeNames.String).Set(
        "KAIST N1 Smart Space Lab")
    prim.CreateAttribute("lapras:samplePayload",
                         Sdf.ValueTypeNames.String).Set(_sample_payload_json())

    # Default interior camera baked into the USD.
    UsdGeom.Xform.Define(stage, "/World/Cameras")
    cam = UsdGeom.Camera.Define(stage, "/World/Cameras/InteriorCam")
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*CAM_EYE),
                                   Gf.Vec3d(*CAM_TARGET),
                                   Gf.Vec3d(*CAM_UP))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())
    cam.GetFocalLengthAttr().Set(18.0)
    cam.GetHorizontalApertureAttr().Set(24.0)
    cam.GetVerticalApertureAttr().Set(15.0)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 1000.0))

    root_layer.Save()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    LAYERS_DIR.mkdir(parents=True, exist_ok=True)
    build_materials()
    build_lights()
    build_room_shell()
    build_furniture()
    build_sensors()
    build_root()
    print(f"Authored scene at {SCENE_DIR}")


if __name__ == "__main__":
    main()
