"""Sidestep: foundation models drive a Unitree G1 humanoid along New York City sidewalks and across crosswalks
among pedestrians, some of whom do not notice the robot (``scripts/bench/run.py``).

A model sees the image of the robot's head camera (task ``G1Patrol-Navigate-NYC-GameView``: the tiles drawn as in the
demo, animated people) and the task in words, and returns velocity commands for the G1's walking policy; the simulation
waits while it thinks, so latency does not change the outcome (it is reported separately). Every robot plays one
episode whose tile, difficulty, start, goal and pedestrians are fixed by the seed, so all models are evaluated on the
same episodes and can be compared episode by episode.

* :mod:`.protocol`: setups (sidewalk, crossing), tracks (language, marker, goal), outcomes and metrics;
* :mod:`.controllers`: the models and baselines behind one interface (:class:`.controllers.Controller`);
* :mod:`.views`: the camera projection and the destination marker of the marker track.
"""
