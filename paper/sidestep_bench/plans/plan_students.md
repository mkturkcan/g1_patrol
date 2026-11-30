# Non-privileged RL references (fixed 2026-11-02 12:07 UTC, before any student result was seen)

Policies: the released lidar (Livox MID-360) and depth-camera (RealSense D435i) students
(logs/rsl_rl/g1_nyc_{lidar,camera}_student/release, model_1499), distilled from the released teacher that Sidestep
already reports (logs/rsl_rl/g1_nyc_teacher/release, model_9999) by scripts/reproduce/3_students.sh. No retraining.

Runs: scripts/bench/run_policy.py in the benchmark's world with the students' sensors (tasks
G1Patrol-Navigate-NYC-GameView-Lidar / -Camera), sensor noise on as in the students' own evaluation, observation
randomness on a separate random stream (run_policy.isolate_rng); goal track (the policies take the goal's position),
test seeds 1-3, both setups, 32 robots per run (96 episodes per cell), labels rl_lidar_student / rl_camera_student
under logs/bench_students. A smoke run of the lidar student on crossing seed 1 was started at 12:07:12 UTC, 19 s before
this plan was saved; its result had not been read when the plan was written.

Identity check (before any analysis): the teacher run in each student world (--agent rsl_rl_teacher_cfg_entry_point,
labels rl_teacher_{lidar,camera}world) must reproduce its GameView runs (logs/bench/rl_teacher) episode by episode
(outcome, time, path length) in all six (setup, seed) runs. If it does not, the student results are reported only as
rates on their own episodes, without paired comparisons.

Analyses:
1. Success and pedestrian contact per cell and pooled over the two setups, 95% Wilson intervals.
2. The privileged gap: teacher minus each student, paired by episode, pooled over setups (primary) and per setup;
   95% bootstrap intervals, exact McNemar tests, Holm over the two students (pooled) and over the four setup cells.
3. Exploratory: the models with the interface (Table 1's planned run) and with the onboard camera tracker
   (bench_e3, full-camera) minus each student, goal track, pooled over setups, paired, unadjusted.
