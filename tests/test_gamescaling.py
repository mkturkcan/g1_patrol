"""Tests for the GameScaling bridge (prompt, reply parsing, keys to commands, destination marker)."""

import math

import numpy as np
import pytest

from g1_patrol import gamescaling as gs


def test_prompt_keeps_the_model_template():
    prompt = gs.system_prompt()
    for header in ("**Game Rules**", f"**Common Keys in {gs.GAME_NAME}**", "**Output Format**", "**Explanation**",
                   "**Key Naming Rules**"):
        assert header in prompt
    assert prompt.startswith(gs.OPENING.format(name=gs.GAME_NAME))
    assert gs.MOUSE_AIM_LINE in prompt and "- W -> Walk forward" in prompt


def test_parse_action_reads_the_chunk_after_the_reasoning():
    text = "<think>the format is <|action_start|>0 0 0 ; LB ; ; ; ; ; <|action_end|></think>" \
           "<|action_start|>-37 -3 0 ; LB S ; LB ; ; W Shift ; Foo W ; <|action_end|>"
    a = gs.parse_action(text)
    assert a.parsed and a.mouse == (-37.0, -3.0, 0.0)
    assert a.steps == [["LB", "S"], ["LB"], [], ["W", "Shift"], ["W"], []]  # unknown keys dropped
    assert not gs.parse_action("<think>never closed").parsed
    assert gs.parse_action("garbage").history_text == gs.NOOP_ACTION_TEXT


def test_command_map():
    cmd = gs.CommandMap(hfov_deg=90.0)
    walk = gs.parse_action("<|action_start|>0 0 0 ; W ; W ; W ; W Shift ; W Shift ; W Shift<|action_end|>")
    vx, vy, wz = cmd(walk)
    assert vx == pytest.approx((3 * 1.0 + 3 * 0.4) / 6) and vy == 0.0 and wz == 0.0
    side = gs.parse_action("<|action_start|>0 0 0 ; A ; A ; A ; D ; ; <|action_end|>")
    assert cmd(side)[1] == pytest.approx(0.15 * 2 / 6)
    # the mouse turns the body towards the image point X per-mille right of the center: right is a negative yaw
    turn = gs.parse_action("<|action_start|>50 0 0 ; ; ; ; ; ; <|action_end|>")
    assert cmd(turn)[2] == pytest.approx(-math.atan(0.1) / gs.CHUNK_S)
    big = gs.parse_action("<|action_start|>-900 0 0 ; ; ; ; ; ; <|action_end|>")
    assert cmd(big)[2] == pytest.approx(1.0)  # limited to the walker's yaw rate
    slow = gs.CommandMap(hfov_deg=90.0, duration_s=0.8)  # the chunk executed over 0.8 s: the same turn, 4x slower
    assert slow(turn)[2] == pytest.approx(cmd(turn)[2] / 4) and slow(walk)[0] == pytest.approx(vx)
