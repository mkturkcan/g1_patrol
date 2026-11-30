"""The camera projection and the destination marker of the marker track (no simulator imports)."""

from __future__ import annotations

import numpy as np


def project(point_w, cam_pos_w, cam_rot_w):
    """A world point in the camera's optical frame (x right, y down, z forward; ``cam_rot_w``: the optical axes in the
    world, columns) and whether it is in front of the camera."""
    p = np.asarray(cam_rot_w).T @ (np.asarray(point_w, dtype=np.float64) - np.asarray(cam_pos_w, dtype=np.float64))
    return p, p[2] > 0.05


def pixel(p_cam, intrinsics):
    """The pixel (u, v) of a point in the optical frame, or None behind the camera."""
    if p_cam[2] <= 0.05:
        return None
    uv = np.asarray(intrinsics) @ (p_cam / p_cam[2])
    return float(uv[0]), float(uv[1])


def draw_marker(image, p_cam: np.ndarray, uv, distance: float):
    """Draw the destination marker on a PIL image: a yellow diamond with the distance below it where the destination
    is in view, otherwise an arrow at the left or right edge pointing towards it."""
    from PIL import ImageDraw, ImageFont

    w, h = image.size
    d = ImageDraw.Draw(image)
    yellow, dark = (255, 214, 0), (30, 30, 30)
    try:
        font = ImageFont.load_default(size=max(12, h // 24))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    label = f"{distance:.0f} m"
    if uv is not None and 8 <= uv[0] <= w - 8 and 8 <= uv[1] <= h - 8:
        u, v = uv
        s = max(7, h // 40)
        d.polygon([(u, v - s), (u + s, v), (u, v + s), (u - s, v)], fill=yellow, outline=dark, width=2)
        d.text((u, v + s + 3), label, fill=yellow, font=font, anchor="mt", stroke_width=2, stroke_fill=dark)
        return image
    left = p_cam[0] < 0  # to the left of the view (or behind and to the left)
    y = h / 2 if uv is None else min(max(uv[1], 0.2 * h), 0.8 * h)
    s = max(10, h // 24)
    x = 6 if left else w - 6
    tip, back = (x, y), (x + (2 * s if left else -2 * s), y)
    d.polygon([tip, (back[0], y - s), (back[0], y + s)], fill=yellow, outline=dark, width=2)
    d.text((back[0] + (4 if left else -4), y + s + 2), label, fill=yellow, font=font, anchor="lt" if left else "rt",
           stroke_width=2, stroke_fill=dark)
    return image
