"""People tracking from the robot's own sensors, replacing the simulator's pedestrian states for the predictive interface
(analysis variants ``--perception camera`` and ``--perception noisy`` of ``scripts/bench/run.py``).

* :class:`CameraPeopleTracker`: a COCO person detector (torchvision Faster R-CNN, ResNet-50 FPN v2) on the head camera's
  image, each detection placed in 3D from the depth image under its torso, and tracked across decisions in the tile
  frame with the robot's odometry (greedy nearest-neighbour association, alpha-filtered finite-difference velocity);
  only the camera's 90 degree field of view is covered.
* :func:`noisy_people`: the simulator's pedestrians in every direction degraded as a 360 degree lidar tracker would
  report them (position and velocity noise, missed detections, limited range).

Both return what :attr:`g1_patrol.bench.controllers.Observation.people` holds: (m forward, m left, m/s forward, m/s
left) per person, in the robot's frame (the person's own velocity, not relative to the robot).
"""

from __future__ import annotations

import math

import numpy as np


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class CameraPeopleTracker:
    """Detects and tracks people in the head camera's images, one track list per robot."""

    def __init__(self, n: int, device: str, hfov_deg: float = 90.0, score: float = 0.7, max_range: float = 8.0,
                 gate: float = 1.0, alpha: float = 0.6, keep_s: float = 1.0):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

        self.torch = torch
        self.device = device
        self.model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().to(device)
        self.hfov, self.score, self.max_range = math.radians(hfov_deg), score, max_range
        self.gate, self.alpha, self.keep_s = gate, alpha, keep_s
        self.tracks: list[list[dict]] = [[] for _ in range(n)]  # per robot: {"p", "v", "t", "hits"} in the tile frame
        self.last_t = [-1.0] * n

    def detect(self, images: list[np.ndarray], depths: list[np.ndarray], cameras: list) -> list[list[tuple]]:
        """(m forward, m left) from the camera of each detected person, per image."""
        torch = self.torch
        with torch.no_grad():
            batch = [torch.from_numpy(np.ascontiguousarray(im)).to(self.device).permute(2, 0, 1).float() / 255.0
                     for im in images]
            outs = []  # (in chunks: the GPU is shared with the simulation and an inference server)
            for k in range(0, len(batch), 4):
                outs += [{key: v.cpu() for key, v in o.items()} for o in self.model(batch[k:k + 4])]
            del batch
            with torch.cuda.device(torch.device(self.device)):  # (give the cached activations back to the other
                torch.cuda.empty_cache()  # jobs on this GPU)
        result = []
        for out, depth, camera in zip(outs, depths, cameras):
            h, w = depth.shape
            f = (w / 2) / math.tan(self.hfov / 2)
            keep = (out["labels"] == 1) & (out["scores"] >= self.score)
            people = []
            for x1, y1, x2, y2 in out["boxes"][keep].cpu().numpy():
                bw, bh = x2 - x1, y2 - y1
                u0, u1 = int(x1 + 0.3 * bw), int(math.ceil(x2 - 0.3 * bw))
                v0, v1 = int(y1 + 0.3 * bh), int(math.ceil(y1 + 0.7 * bh))
                patch = depth[max(v0, 0):min(v1, h), max(u0, 0):min(u1, w)]
                patch = patch[(patch > 0.2) & (patch < 30.0)]
                if patch.size == 0:
                    continue
                z = float(np.median(patch))
                xc, yc = ((x1 + x2) / 2 - w / 2) * z / f, (y1 + 0.5 * bh - h / 2) * z / f
                rot, _ = camera
                p = np.asarray(rot) @ np.array([xc, yc, z])
                if math.hypot(p[0], p[1]) <= self.max_range:
                    people.append((float(p[0]), float(p[1])))
            result.append(people)
        return result

    def update(self, i: int, t: float, pose: tuple, cam_offset: tuple, detections: list[tuple]) -> list[tuple]:
        """Tracks of robot ``i`` after the detections at time ``t`` (from the camera, robot level frame), as people."""
        if t < self.last_t[i]:  # a new episode
            self.tracks[i] = []
        dt = t - self.last_t[i] if self.last_t[i] >= 0 else 0.0
        self.last_t[i] = t
        x, y, yaw = pose
        r = _rot(yaw)
        pts = [r @ (np.array(d) + np.array(cam_offset)) + np.array([x, y]) for d in detections]
        tracks = self.tracks[i]
        for tr in tracks:
            tr["pred"] = tr["p"] + tr["v"] * (t - tr["t"])
        used = set()
        for k in sorted(range(len(pts)), key=lambda k: np.linalg.norm(pts[k] - np.array([x, y]))):
            best = min((tr for tr in tracks if id(tr) not in used), key=lambda tr: np.linalg.norm(tr["pred"] - pts[k]),
                       default=None)
            if best is not None and np.linalg.norm(best["pred"] - pts[k]) < self.gate:
                gap = t - best["t"]
                if gap > 1e-3:
                    v_obs = (pts[k] - best["p"]) / gap
                    best["v"] = v_obs if best["hits"] == 1 else self.alpha * v_obs + (1 - self.alpha) * best["v"]
                best["p"], best["t"], best["hits"] = pts[k], t, best["hits"] + 1
                used.add(id(best))
            else:
                tr = {"p": pts[k], "v": np.zeros(2), "t": t, "hits": 1}
                tracks.append(tr)
                used.add(id(tr))
        self.tracks[i] = [tr for tr in tracks if t - tr["t"] <= self.keep_s]
        out = []
        for tr in self.tracks[i]:
            p = tr["p"] + tr["v"] * (t - tr["t"])  # (a person not seen this time: where the track predicts them)
            rel, vel = r.T @ (p - np.array([x, y])), r.T @ tr["v"]
            out.append((float(rel[0]), float(rel[1]), float(vel[0]), float(vel[1])))
        return out


def noisy_people(people: list[tuple], rng: np.random.Generator, pos_sigma: float = 0.1, range_sigma: float = 0.02,
                 vel_sigma: float = 0.15, p_miss: float = 0.1, max_range: float = 8.0) -> list[tuple]:
    """The pedestrians as a 360 degree lidar tracker reports them: Gaussian position noise growing with distance,
    velocity noise, a share missed, none beyond ``max_range``."""
    out = []
    for f, l, vf, vl in people:
        d = math.hypot(f, l)
        if d > max_range or rng.random() < p_miss:
            continue
        s = pos_sigma + range_sigma * d
        out.append((f + rng.normal(0, s), l + rng.normal(0, s), vf + rng.normal(0, vel_sigma),
                    vl + rng.normal(0, vel_sigma)))
    return out
