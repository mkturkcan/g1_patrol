"""Where the characters and motions come from, and where their motion libraries are cached.

* NVIDIA Isaac Sim 6.1 assets (not redistributed): the People characters, the biped skeleton of Isaac Sim's animation
  clips, and walking and idle clips of Isaac Sim's motion library.
* The 100STYLE dataset (I. Mason, S. Starke and T. Komura, 2022; CC BY 4.0) as retargeted onto one skeleton by D.
  Holden (``orangeduck/100style-retarget``, CC BY 4.0): styled walks and idles.

Libraries are built by ``scripts/assets/build_people_motions.py`` into :func:`default_root` (``$G1_PATROL_PEOPLE_MOTIONS``
or ``~/.cache/g1_patrol/people_motions``), one ``<character>.npz`` per character.
"""

from __future__ import annotations

import os

NVIDIA = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/People"
BIPED = "Characters/biped_demo/biped_demo_meters.usd"
NVIDIA_CHARACTERS = {
    "F_Business_02": "Characters/F_Business_02/F_Business_02.usd",
    "F_Medical_01": "Characters/F_Medical_01/F_Medical_01.usd",
    "M_Medical_01": "Characters/M_Medical_01/M_Medical_01.usd",
    "female_police_01": "Characters/female_adult_police_01_new/female_adult_police_01_new.usd",
    "female_police_02": "Characters/female_adult_police_02/female_adult_police_02.usd",
    "female_police_03": "Characters/female_adult_police_03_new/female_adult_police_03_new.usd",
    "male_construction_01": "Characters/male_adult_construction_01_new/male_adult_construction_01_new.usd",
    "male_construction_03": "Characters/male_adult_construction_03/male_adult_construction_03.usd",
    "male_construction_05": "Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd",
    "male_police_04": "Characters/male_adult_police_04/male_adult_police_04.usd",
}
WALKS = ["MoveWalkSlow/WalkSlowForward", "MoveWalkSlow/WalkSlowForward_01", "MoveWalkSlow/WalkSlowRandom",
         "MoveWalkSlow/WalkSlowRandom_01", "MoveWalk/WalkRandom", "MoveWalk/WalkRandom_01", "MoveWalk/WalkForward",
         "MoveWalk/WalkForward_01", "MoveWalk/WalkTurns_02", "MoveWalk/WalkTurns_04", "MoveWalk/WalkTurns_05",
         "MoveWalk/WalkTurns_14", "MoveWalk/WalkTurns_15", "MoveWalk/WalkArc"]  # fmt: skip
"""Clips of Isaac Sim's motion library (``MotionLibrary/BuiltinActions/<clip>.usd``) from which gait cycles are taken."""
STAND = "Idle/Idle"
NVIDIA_IDLES = ["Idle/Idle", "Idle/IdleTired", "Idle/IdleTilt"]
STYLE_ZIP = "https://theorangeduck.com/media/uploads/Geno/100style-retarget/bvh.zip"
STYLE_BIND = "https://raw.githubusercontent.com/orangeduck/100style-retarget/master/Geno_bind.bvh"
LAYERS = ["OnPhoneLeft", "OnPhoneRight", "HandsInPockets", "ArmsFolded", "ArmsBehindBack", "Proud", "Depressed"]
"""100STYLE styles whose upper body is laid over the gait (``<style>_FW.bvh``)."""
STYLE_IDLES = ["Neutral", "OnPhoneLeft", "OnPhoneRight", "HandsInPockets", "ArmsFolded", "ArmsBehindBack"]
"""100STYLE styles whose idle (``<style>_ID.bvh``, a stationary stretch) characters stand in."""


def default_root() -> str:
    return os.environ.get("G1_PATROL_PEOPLE_MOTIONS", os.path.expanduser("~/.cache/g1_patrol/people_motions"))


def characters_root() -> str:
    """Where imported characters live (``$G1_PATROL_CHARACTERS`` or ``~/.cache/g1_patrol/characters``): the crowds draw
    those with a motion library."""
    return os.environ.get("G1_PATROL_CHARACTERS", os.path.expanduser("~/.cache/g1_patrol/characters"))


def library_path(character: str, root: str | None = None) -> str:
    return os.path.join(root or default_root(), f"{character}.npz")
