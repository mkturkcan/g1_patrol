"""Tests for the benchmark's protocol, views and controllers (no simulator, no model server)."""

import math

import numpy as np
import pytest

from g1_patrol.bench import controllers as c
from g1_patrol.bench.protocol import SETUPS, bootstrap, goal_text, summarize, wilson
from g1_patrol.bench.views import draw_marker, pixel, project


def _episode(outcome, start=10.0, final=5.0, path=6.0, time=10.0, near=1.0):
    return {"outcome": outcome, "start_dist": start, "final_dist": final, "path_len": path, "time": time, "near_time": near}


def test_summarize():
    eps = [_episode("goal_reached", final=0.0, path=12.5), _episode("pedestrian_collision"), _episode("time_out")]
    m = summarize(eps)
    assert m["episodes"] == 3 and m["goal_reached_rate"] == pytest.approx(1 / 3)
    assert m["progress"] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert m["spl"] == pytest.approx((10.0 / 12.5) / 3)
    assert m["contacts_per_10m"] == pytest.approx(10 * 1 / (10 + 5 + 5))  # one contact in 20 m of progress
    assert m["mean_time_to_goal_s"] == pytest.approx(10.0)
    lo, hi = wilson(1, 3)
    assert 0 < lo < 1 / 3 < hi < 1
    lo, hi = bootstrap(np.ones(20))
    assert lo == hi == 1.0


def test_goal_text():
    assert goal_text((11.24, -2.0)) == "The goal is 11.2 m ahead and 2.0 m to the right (11.4 m away)."


def test_project_and_marker():
    from PIL import Image

    k = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]])
    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # looking along world +x
    p, ahead = project([5.0, 0.0, 1.0], [0.0, 0.0, 1.0], rot)
    assert ahead and pixel(p, k) == pytest.approx((320.0, 180.0))
    p, _ = project([5.0, -5.0, 1.0], [0.0, 0.0, 1.0], rot)
    assert pixel(p, k)[0] > 320.0  # world -y is to the right
    p, ahead = project([-5.0, 1.0, 1.0], [0.0, 0.0, 1.0], rot)
    assert not ahead and pixel(p, k) is None and p[0] < 0
    image = draw_marker(Image.new("RGB", (640, 360)), p, None, 12.3)
    assert np.asarray(image)[:, :40].max() > 0  # an arrow at the left edge


def test_baselines():
    obs = c.Observation(image=None, goal=(1.0, 1.0))
    assert c.GoalSeeker().act(0, obs).command == (0.3, 0.0, 1.0)  # 45 deg to the left: slow down and turn left
    assert c.Forward().act(0, obs).command == (1.0, 0.0, 0.0)


def test_gamescaling_prompts():
    g = c.GameScaling(2, "sidewalk", "language", "http://127.0.0.1:1/v1")
    assert "Playing Sidewalk".lower() in g.prompt.lower() and "end of the block" in g.prompt
    g = c.GameScaling(1, "crossing", "marker", "http://127.0.0.1:1/v1")
    assert "City Walk" in g.prompt and "yellow diamond" in g.prompt
    with pytest.raises(ValueError):
        c.GameScaling(1, "sidewalk", "goal", "http://127.0.0.1:1/v1")


def test_chat_vlm_request_and_parse(monkeypatch):
    from PIL import Image

    v = c.ChatVLM(1, "sidewalk", "goal", "http://127.0.0.1:1/v1", chunk_steps=5)
    assert SETUPS["sidewalk"].instruction in v.prompt and "0.5 s" in v.prompt and "- veer left:" in v.prompt
    obs = c.Observation(image=Image.new("RGB", (64, 36)), goal=(3.0, 0.5))
    body = v.request(0, obs)
    assert body["structured_outputs"]["choice"][0] == "forward"
    assert "The goal is 3.0 m ahead and 0.5 m to the left" in body["messages"][1]["content"][0]["text"]

    class Reply:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": self.text}}]}

    monkeypatch.setattr(v.sessions[0], "post", lambda *a, **k: Reply("veer left"))
    d = v.act(0, obs)
    assert d.parsed and d.command == (0.6, 0.0, 0.6)
    monkeypatch.setattr(v.sessions[0], "post", lambda *a, **k: Reply("<think>forward? no</think>forward slowly"))
    assert v.act(0, obs).command == (0.4, 0.0, 0.0)  # the last action named after the reasoning
    assert "veer left, forward slowly" in v.request(0, obs)["messages"][1]["content"][0]["text"]


def test_egoactor_plan_follows_reference_parser():
    # sidesteps first (capped at 0.3 m), then turn and move in the order of the reply
    plan, found = c.egoactor_plan("Turn left 12.7 degrees\nMove forward 2.28 meters\nRight sidewalk 1.86 meters")
    assert found == ["side right 0.3", "turn left 12.7", "move forward 2.28"]
    n_side, n_turn = round(0.3 / 0.15 / c.STEP_S), round(math.radians(12.7) / 0.8 / c.STEP_S)
    assert plan[:n_side] == [(0.0, -0.15, 0.0)] * n_side
    assert plan[n_side:n_side + n_turn] == [(0.0, 0.0, 0.8)] * n_turn
    assert plan[n_side + n_turn:] == [(0.6, 0.0, 0.0)] * round(2.28 / 0.6 / c.STEP_S)
    # small turns and sidesteps are dropped, as in the reference; nothing to do stands still for 0.5 s
    plan, found = c.egoactor_plan("Turn right 4.0 degrees\nLeft sidewalk 0.03 meters")
    assert found == [] and plan == [(0.0, 0.0, 0.0)] * 5
    plan, found = c.egoactor_plan("Stop and no action")
    assert found == [] and plan == [(0.0, 0.0, 0.0)] * 5
    plan, _ = c.egoactor_plan("Move backward 0.4 meters")
    assert plan == [(-0.4, 0.0, 0.0)] * 10
