# Sanity episodes without pedestrians (adapter check)

Written 2026-11-04 23:54:06 UTC, before any run of it (a smoke run with two robots on held-out seed 7 follows this note and is not
analysed).

- Question: can each navigation model, through its benchmark adapter, reach the goal when no pedestrian is present?
  This separates failures of the models (or adapters) at walking to a goal among the tiles' structures from failures
  caused by pedestrians.
- Episodes: the benchmark's goal-track episodes of test seeds 1-3, sidewalk and crossing (192 per controller), with
  every pedestrian slot inactive (`run.py --no_people`): the same tiles, starts and goals, nobody enters.
- Controllers, through their benchmark configurations (native clocks): CityWalker, EgoActor-8B, LightNav-0,
  InternVLA-N1 System 2, and the blind goal seeker and walking straight as references.
- Reported descriptively: per controller, success, structure contact, roadway entry and time-out with 95% Wilson
  intervals, and each navigation model's success against the blind goal seeker's on the same episodes (paired
  difference, 95% bootstrap interval, exact McNemar test, Holm over the four models).
- Labels in logs/bench_nopeople: `<model>` as in the benchmark.
