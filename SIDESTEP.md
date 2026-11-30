# Sidestep: benchmark code, experiments and figures

Sidestep is a closed-loop benchmark in which foundation models steer the simulated Unitree G1 through the New York
street tiles of this repository from its head camera, on the same seeded episodes as planners and
reinforcement-learning policies. This file describes where everything is, how to run a model, and how each number,
table and figure of the paper is produced.

[Project page](https://mehmetkeremturkcan.com/g1_patrol/sidestep/) |
[Preprint](docs/sidestep/sidestep.pdf) | [Supplement](docs/sidestep/sidestep_supp.pdf) |
[Logs of every run](https://huggingface.co/datasets/mehmetkeremturkcan/sidestep-logs)

## Layout

```
src/g1_patrol/bench/            the benchmark as a library (no simulator imports except where noted)
  protocol.py                   setups, tracks, outcomes, metrics, Wilson and bootstrap intervals
  controllers.py                Observation, Decision and one adapter per model family; VLMnav arrows and the
                                predictive affordance interface (PAI); the fixed rule, dynamic window and ORCA
  planners.py                   Route-ORCA: ORCA with a remembered map and a route
  citywalker.py                 CityWalker re-implemented for inference (weights loaded strictly, no remote code)
  tracker.py, onboard.py        the head camera's pedestrian tracker; noise models of onboard perception
  views.py                      marker and overlay drawing
  prompts/                      every prompt, verbatim
src/g1_patrol/gamescaling.py    the GameScaling client and its key-to-command map
src/g1_patrol/humans/           animated pedestrians (retargeting, gait cycles, foot lock, crowds); see PEOPLE.md
src/g1_patrol/tasks/navigation/config/g1/gameview_env_cfg.py   the benchmark's environment (head camera, 32 robots)

scripts/bench/
  run.py                        one model on one cell (setup, track, seed): the benchmark's entry point
  run_policy.py                 the same episodes for an RSL-RL navigation policy (privileged, lidar, depth camera)
  sched.py, cvpr_jobs.py        job files for every experiment of the paper and a per-GPU scheduler
  envs/setup_*.sh               conda environments of the model servers (vLLM 0.32, Hy-Embodied, InternNav, LightNav)
  internvla_dual_server.py      server of the InternVLA-N1 dual system
  cosmos_frame_server.py, sim_transfer_frame_server.py, stream_transfer.py, omni_ext/
                                the realism track: Cosmos transfers, streamed into the control loop
  cvpr_numbers.py               every number, table row and figure of the paper from the logs
  report.py, ablations.py, behavior.py, contacts.py, crowd.py, factorial.py, dev_compare.py, compare_runs.py
                                analyses (paired tests, contact attribution, factorial effects)
  perception_probe.py, think_probe.py, facing_check.py, facing_stream.py, realism_judge.py, latency_probe.py
                                offline probes that need a model server but no simulation
  figures.py, make_paper.sh     figures and tables of the supplement's later sections
  film.py, video.py             filming logged episodes; the study video
  route_orca_jobs.py, route_orca_numbers.py   the Route-ORCA study
  pack_logs.py, fetch_logs.py   release and download of the logs

scripts/figures/
  sidestep_diagrams.py          Figures 1 and 2 (vector; style of make_diagrams.py)
  sidestep_page.py, sidestep_page.html   the project page with its interactive charts, from the paper's tables

paper/sidestep_bench/           LaTeX sources; numbers/, tables/ and figures/ are generated (see its README)
docs/sidestep/                  the project page, the PDFs and the clips
tests/test_bench.py, test_gamescaling.py, test_planners.py, test_humans.py
```

## Running a model

Installation is the repository's (README, "Installation"): Isaac Lab 3.0 with Isaac Sim 6.1 in the `isaaclab3`
environment. A run needs a GPU for the simulation and, for a model, an inference server.

```bash
# a planner needs no server: ORCA on the Sidewalk setup, goal track, seed 1 (32 episodes, about 3 minutes)
python scripts/bench/run.py --model orca --setup sidewalk --track goal --seed 1 \
    --plan_s 0.1 --motion_arrows 2.0 --lidar_arrows --roadway_arrows --people360 --half_width 0.40 \
    --out logs/bench_test/orca_full/sidewalk-goal-s1 \
    --device cuda:0 --kit_args=--/renderer/multiGpu/activeCudaGpus=0, physics=isaacsim_physx

# a vision-language model behind an OpenAI-compatible server, through VLMnav's arrows
python scripts/bench/run.py --model vlmnav --server http://127.0.0.1:8003/v1 --served_name vlm27 \
    --setup crossing --track goal --seed 1 --out logs/bench/qwen3.5-27b-vlmnav/crossing-goal-s1 --device cuda:0
```

`run.py` writes `episodes.jsonl` (one line per robot), `decisions.jsonl` (every decision with the model's reply),
`metrics.json` and `config.json` (the settings and the prompt). The exact arguments of every run of the paper are in
`scripts/bench/cvpr_jobs.py`, which writes job files for `sched.py`:

```bash
python scripts/bench/cvpr_jobs.py all --out logs/jobs
python scripts/bench/sched.py logs/jobs/jobs_test.jsonl 2      # two simulations per GPU; finished jobs are skipped
```

### Models

| Family | Models | `--model` | Served with |
|---|---|---|---|
| General vision-language | Qwen3.5-9B, 27B, 122B-A10B; Qwen3.8-27B | `chat_vlm`, `vlmnav` | vLLM 0.17 |
| General vision-language | Gemma 4 31B, Qwen3.8-Flash-Next | `chat_vlm`, `vlmnav` | `envs/setup_vllm032.sh` |
| Embodied reasoning | MiMo-Embodied-7B, Embodied-R1.5-8B, UnifoLM-ER-1-4B | `chat_vlm`, `vlmnav` | vLLM 0.17 |
| Embodied reasoning | Hy-Embodied-VLM-1.0 | `vlmnav` | `envs/setup_hyembodied.sh` |
| Navigation | EgoActor-8B | `egoactor` | vLLM 0.17 |
| Navigation | InternVLA-N1 (System 2; dual system) | `internvla_n1`, `internvla_n1_dual` | vLLM; `envs/setup_internnav.sh` and `internvla_dual_server.py` |
| Navigation | LightNav-0 | `lightnav0` | `envs/setup_lightnav.sh` |
| Navigation | CityWalker | `citywalker --weights model.safetensors` | in process |
| Game agent | GameScaling-9B | `gamescaling` | vLLM 0.17 |
| References | stand still, walk straight, goal seeker, fixed rule, dynamic window, ORCA, Route-ORCA | `idle`, `forward`, `goal_seeker`, `vlmnav_rule`, `dwa`, `orca`, `route_orca` | none |
| References | RL policies (privileged state, lidar, depth camera) | `run_policy.py` | none |

No model weights are in this repository. Each setup script pins the versions its authors validated; the supplement
(Models, Model adapters, Prompts) gives every model's serving flags, input format and prompt. The interface is chosen
by flags: `chat_vlm` asks for one of ten named actions, `vlmnav` draws arrows, and the PAI is `vlmnav` with the flags of
the constant `FULL` in `cvpr_jobs.py` (anticipation over 2 s, lidar, roadway map, 360 degree tracks, a 0.40 m corridor,
checked steps and the avoidance prompt).

### Realism track

`sim_transfer_frame_server.py` serves Cosmos3-Nano-Sim-Transfer; `run.py --transfer_stream <server>` sends each
robot's control image as it is rendered and gives the model the streamed transfer, while the simulator keeps the state
(`scripts/bench/realism_cl.py` compares the two arms on the same episodes).

## Results without the simulator

The text logs of every run (about 1 GB unpacked; videos and image dumps excluded) are on Hugging Face:

```bash
python scripts/bench/fetch_logs.py                      # all of them, into logs/
python scripts/bench/fetch_logs.py bench_test bench_planner
PYTHONPATH=src python scripts/bench/compare_runs.py logs/bench_planner/test logs/bench_test:orca_full route_orca
```

## From logs to the paper

```bash
PYTHONPATH=src python scripts/bench/cvpr_numbers.py      # paper/sidestep_bench/{numbers/macros.tex, tables, figures}
python scripts/bench/route_orca_numbers.py               # numbers/route_orca.tex and the page's Route-ORCA row
bash scripts/bench/make_paper.sh                         # the supplement's later tables and figures (supp/)
python scripts/figures/sidestep_diagrams.py --icons <lucide-static>/icons   # Figures 1 and 2
(cd paper/sidestep_bench && tectonic main.tex && tectonic supp.tex)
python scripts/figures/sidestep_page.py                  # docs/sidestep/index.html
```

No number is typed into the text: the sections use macros from `numbers/`. The example figures (model views, render and transfer pairs) need the
image dumps and videos of their runs, which are not in the released logs.

| Item | Produced by | Reads |
|---|---|---|
| Fig. 1, scenarios, interfaces and setup | `scripts/figures/sidestep_diagrams.py` (`teaser`) | `docs/media/stills`, `logs/bench_views`, `figures/realism_cl.pdf` |
| Fig. 2, the closed loop | `scripts/figures/sidestep_diagrams.py` (`overview`) | the same |
| Table 1, related benchmarks | written in `sections/related.tex` | |
| Table 2, inputs of each decision maker | written in `sections/` | |
| Fig. 3, success of every controller; leaderboard table | `cvpr_numbers.py` `leaderboard_part` | `logs/bench`, `bench_test`, `bench_e2`, `bench_students` |
| Tests across controllers | `cvpr_numbers.py` `benchmark_tests_part` | the same |
| Failure analysis, perception probe | `perceive_part`, `contact_shift_part`; `perception_probe.py` | `logs/bench_perceive`, `bench_views2` |
| Fig. 4, main effects of the interface's components | `cvpr_numbers.py` `factorial_part`; `factorial.py` | `logs/bench_fact` |
| Planner and learned references | `dwa_part`, `students_part`, `crowd_part`, `camref_part` | `logs/bench_test`, `bench_students`, `bench_crowd2`, `bench_camref` |
| Route-ORCA paragraph | `route_orca_numbers.py` | `logs/bench_planner` |
| Onboard perception | `perception_part` | `logs/bench_e3` |
| Figs. 5 and 6, closed-loop realism | `cvpr_numbers.py` `realism_cl_part` | `logs/bench_realism_cl` |
| Supplement: scenes, transfers, failures, outcomes, contacts | `scripts/bench/figures.py`, `contacts.py` via `make_paper.sh` | `logs/bench`, `bench_gallery`, `bench_realism`, `bench_contacts` |
| Project page charts and table | `scripts/figures/sidestep_page.py` | `paper/sidestep_bench/tables` |
| Clips on the page; study video | `scripts/bench/film.py`, `video.py` | a run replayed with `run.py --replay --trace` |

## Protocol

Test seeds are 1 to 3 (192 goal-track episodes per controller), development seeds 7 and 8 (7 to 10 for Route-ORCA),
and seeds 4 to 6 replicate the headline configurations. The analysis plans, written before their runs, are in
`paper/sidestep_bench/plans/`. Comparisons are paired on the same episodes: exact McNemar tests, 95% bootstrap
intervals over episodes, Holm adjustment within each family of comparisons; rates have 95% Wilson intervals.

## Pedestrians

The characters, their animation and the MetaHuman import are described in [PEOPLE.md](PEOPLE.md). All published
results use the default crowd (v1); `G1_PATROL_PEOPLE=v2` selects the motion-capture gait with foot locking, and
`run.py` records the choice in `config.json`. The Unreal export script (`scripts/assets/ue/export_metahumans.py`) has
not been run in an Unreal project; no MetaHuman or NVIDIA character asset is redistributed here.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/test_bench.py tests/test_planners.py tests/test_gamescaling.py tests/test_humans.py
```

They need no simulator. `test_planners.py` reproduces ORCA's dead end in a 2D model of the construction chicane and
checks that Route-ORCA passes it.

## Acknowledgments

This research is supported by the ERC for Smart Streetscapes, funded through NSF award EEC-2133516.
