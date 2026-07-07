#!/usr/bin/env python3
"""
lapras_dataset.py — source-agnostic radar<->motion dataset writer (MM-Fi layout).

One writer used by BOTH the Isaac RTX-Radar sim (now) and future real IWR6843-
over-MQTT capture, so the downstream trajectory-reconstruction code is identical
for sim and real.

Layout (mirrors MM-Fi's Environment/Subject/Action indexing):

    <out_root>/E<ee>/S<ss>/A<aa>/
        meta.json            run-level metadata (fps, sensor_pose, coords, taxonomy)
        ground_truth.npz     per-frame arrays (timestamps, root pose, joints)
        action_segments.csv  MM-Fi-style frame-range labels
        video.mp4            /World/Camera render (Checkpoint 2)
        radar/frameNNNNNN.bin   N x 5 float32 (x,y,z,d,I), right-handed (Checkpoint 3)
        radar/point_counts.csv  true N per frame (variable; NOT padded at write time)

Radar frame format matches MM-Fi exactly: each point is 5 float32
(x, y, z, d=Doppler, I=intensity); a frame is a flat N x 5 float32 array.
Point count N is stored as-is (variable) — normalizing to a fixed size is a
loader-time step, never a storage step.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Optional, Sequence

import numpy as np

RADAR_DTYPE = np.float32
RADAR_NCOLS = 5  # x, y, z, d(Doppler), I(intensity)


def compress_labels_to_segments(labels: Sequence[str]) -> str:
    """Per-frame labels -> MM-Fi 'Segments' string, 1-indexed inclusive ranges.

    ['enter','enter','walk','walk','walk','sit'] ->
        'enter:1-2; walk:3-5; sit:6-6'
    """
    segs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            segs.append(f"{labels[start]}:{start + 1}-{i}")
            start = i
    return "; ".join(segs)


def aggregate_radar_frames(
    frames: Sequence[np.ndarray],
    fps: float,
    window_s: float = 0.5,
) -> list[np.ndarray]:
    """MM-Fi-style temporal aggregation: each output frame = all points within a
    ~window_s window ending at that frame (trailing window), concatenated.

    Raw IWR6843 frames are sparse/sometimes empty; aggregation over ~0.5 s lifts
    the count toward ~128 pts/frame. We keep the true (variable) N per frame.
    """
    if not frames:
        return []
    span = max(1, int(round(window_s * fps)))
    out = []
    for i in range(len(frames)):
        lo = max(0, i - span + 1)
        chunk = [f for f in frames[lo:i + 1] if f is not None and len(f)]
        if chunk:
            out.append(np.concatenate(chunk, axis=0).astype(RADAR_DTYPE))
        else:
            out.append(np.zeros((0, RADAR_NCOLS), dtype=RADAR_DTYPE))
    return out


class RunWriter:
    """Accumulates one run's paired (radar, ground-truth) data and writes it out."""

    def __init__(
        self,
        out_root: str,
        env: str = "E01",
        subject: str = "S01",
        action: str = "A01",
        fps: float = 30.0,
        sensor_pose: Optional[dict] = None,
        taxonomy: Optional[Sequence[str]] = None,
        coord_note: str = "",
        extra_meta: Optional[dict] = None,
    ):
        self.env, self.subject, self.action = env, subject, action
        self.fps = float(fps)
        self.sensor_pose = sensor_pose or {}
        self.taxonomy = list(taxonomy or [
            "enter", "walk", "sit", "idle", "sit_to_stand", "exit"])
        self.coord_note = coord_note
        self.extra_meta = extra_meta or {}

        self.dir = os.path.join(out_root, env, subject, action)
        self.radar_dir = os.path.join(self.dir, "radar")
        os.makedirs(self.radar_dir, exist_ok=True)

        # per-frame ground-truth accumulators
        self._ts: list[float] = []
        self._root_pos: list[list[float]] = []
        self._root_quat: list[list[float]] = []   # wxyz
        self._labels: list[str] = []
        self._joints: list[np.ndarray] = []        # each J x 3 (may be empty)
        self.joint_names: Optional[list[str]] = None
        self._radar_counts: list[tuple[int, int]] = []  # (frame_idx, N)

    # -- ground truth -------------------------------------------------------
    def add_frame(
        self,
        timestamp: float,
        root_pos: Sequence[float],
        root_quat: Sequence[float],
        label: str,
        joints: Optional[np.ndarray] = None,
        joint_names: Optional[Sequence[str]] = None,
    ) -> int:
        """Append one frame of ground truth. Returns its 0-based frame index."""
        self._ts.append(float(timestamp))
        self._root_pos.append([float(v) for v in root_pos])
        self._root_quat.append([float(v) for v in root_quat])
        self._labels.append(str(label))
        if joints is not None:
            j = np.asarray(joints, dtype=np.float32).reshape(-1, 3)
            self._joints.append(j)
            if joint_names is not None and self.joint_names is None:
                self.joint_names = list(joint_names)
        else:
            self._joints.append(np.zeros((0, 3), dtype=np.float32))
        return len(self._ts) - 1

    # -- radar (Checkpoint 3) ----------------------------------------------
    def write_radar_frame(self, frame_idx: int, points: np.ndarray) -> int:
        """Write one N x 5 float32 radar frame. Stores true N (no pad/downsample)."""
        pts = np.asarray(points, dtype=RADAR_DTYPE)
        if pts.ndim != 2 or pts.shape[1] != RADAR_NCOLS:
            pts = pts.reshape(-1, RADAR_NCOLS).astype(RADAR_DTYPE)
        path = os.path.join(self.radar_dir, f"frame{frame_idx:06d}.bin")
        pts.tofile(path)
        self._radar_counts.append((frame_idx, int(pts.shape[0])))
        return int(pts.shape[0])

    # -- finalize -----------------------------------------------------------
    def finalize(self) -> str:
        n = len(self._ts)
        # ground_truth.npz
        joints_arr = None
        if self._joints and all(j.shape == self._joints[0].shape for j in self._joints) \
                and self._joints[0].shape[0] > 0:
            joints_arr = np.stack(self._joints, axis=0)  # F x J x 3
        gt = dict(
            timestamps=np.asarray(self._ts, dtype=np.float64),
            root_pos=np.asarray(self._root_pos, dtype=np.float32),
            root_quat=np.asarray(self._root_quat, dtype=np.float32),
            labels=np.asarray(self._labels),
        )
        if joints_arr is not None:
            gt["joints"] = joints_arr
            gt["joint_names"] = np.asarray(self.joint_names or [])
        np.savez(os.path.join(self.dir, "ground_truth.npz"), **gt)

        # action_segments.csv (MM-Fi style)
        seg = compress_labels_to_segments(self._labels)
        with open(os.path.join(self.dir, "action_segments.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Environment", "Subject", "Action", "Segments"])
            w.writerow([self.env, self.subject, self.action, seg])

        # radar point-count manifest
        if self._radar_counts:
            with open(os.path.join(self.radar_dir, "point_counts.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "N"])
                for fi, cnt in self._radar_counts:
                    w.writerow([fi, cnt])

        # meta.json
        meta = dict(
            env=self.env, subject=self.subject, action=self.action,
            fps=self.fps, frame_count=n,
            sensor=dict(
                model="IsaacSim RTX Radar (WPM/DMAT), profile=IWRL6432AOP",
                target_real_sensor="TI IWR6843 (60-64 GHz FMCW)",
                pose=self.sensor_pose,
            ),
            radar_format="N x 5 float32 (x,y,z,d=Doppler,I=intensity), right-handed",
            coordinates=self.coord_note,
            taxonomy=self.taxonomy,
            segments=seg,
            has_joints=joints_arr is not None,
            joint_count=(int(joints_arr.shape[1]) if joints_arr is not None else 0),
        )
        meta.update(self.extra_meta)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        return self.dir


# --------------------------------------------------------------------------
# self-test (no Isaac needed):  python3 lapras_dataset.py
# --------------------------------------------------------------------------
def _selftest():
    import tempfile
    d = tempfile.mkdtemp()
    w = RunWriter(d, fps=10.0, sensor_pose={"pos": [4.9, 3.0, 1.5], "aim": "-x"},
                  coord_note="room Z-up; radar right-handed")
    labels = (["enter"] * 4 + ["walk"] * 12 + ["sit"] * 3 + ["idle"] * 10 +
              ["sit_to_stand"] * 3 + ["exit"] * 8)
    raw = []
    for i, lab in enumerate(labels):
        w.add_frame(timestamp=i / 10.0,
                    root_pos=[4.3 - i * 0.03, 5.4 - i * 0.05, 0.0],
                    root_quat=[1, 0, 0, 0], label=lab,
                    joints=np.random.rand(24, 3).astype(np.float32),
                    joint_names=[f"j{k}" for k in range(24)])
        npts = np.random.randint(0, 40)
        raw.append(np.random.rand(npts, 5).astype(np.float32))
    agg = aggregate_radar_frames(raw, fps=10.0, window_s=0.5)
    for i, fr in enumerate(agg):
        w.write_radar_frame(i, fr)
    out = w.finalize()
    print("wrote", out)
    seg = compress_labels_to_segments(labels)
    print("segments:", seg)
    assert seg.startswith("enter:1-4; walk:5-16; sit:17-19; idle:20-29;")
    # round-trip a radar bin
    import glob
    b = sorted(glob.glob(os.path.join(out, "radar", "*.bin")))[20]
    arr = np.fromfile(b, dtype=np.float32).reshape(-1, 5)
    print("frame 20 radar N =", arr.shape[0])
    gt = np.load(os.path.join(out, "ground_truth.npz"), allow_pickle=True)
    print("gt keys:", list(gt.keys()), "joints:", gt["joints"].shape)
    print("[selftest OK]")


if __name__ == "__main__":
    _selftest()
