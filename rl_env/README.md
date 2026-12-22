# Emergence

Simulation environment for investigating how a swarm of robots can coordinate on construction tasks in harsh environments.

A rover picks up regolith material from a pile and dumps it on the build targets (bases, landing pad, roads). An episode is a success when 80% of the material is deposited. Every seed gives a different layout in a 10 x 10 m arena.

## Quick start

```
cd rl_env
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.train --run runs/ppo
python -m scripts.evaluate runs/ppo --episodes 20 --seed 100
```

Training is 5M steps and takes about 2 hours. Python 3.13.5, run from `rl_env`.

`python -m scripts.drive --policy runs/ppo` shows the policy in the viewer. `python -m scripts.drive` drives the robot by keyboard, `--auto` runs a scripted controller. `python -m scripts.view_layout --seed 0` shows a layout (`--no-settle` to watch the pile fall). On mac the viewers need `mjpython`.

Keys: arrows drive, Home stops, Space pauses, Backspace restarts, Enter next seed, Delete carry, End deposit.

`--materials 27 --envs 8 --timesteps 2000000` trains on a small pile in about 12 minutes.

## Trained policies

`runs/cam_s14` to `runs/cam_s18` are trained with the camera observation, 5M steps each. The number is the training seed in RESULTS.md.

```
python -m scripts.evaluate runs/cam_s14 --episodes 20 --seed 100
python -m scripts.drive --policy runs/cam_s14
```

## Files

| File | What it has |
|---|---|
| `envs/env.py` | the Gymnasium env: observation, reward, episode end, camera memory |
| `simulation/simulator.py` | builds the MuJoCo model, steps it, carry and deposit |
| `simulation/robot.py` | rover model, wheel motors, camera view |
| `simulation/material.py` | the regolith pile and the carry slots on the rover |
| `simulation/task.py` | counts the materials by state and the deposited share |
| `simulation/scenario.py` | random layout of bases, landing pad, roads, pile and rover |
| `scripts/train.py` | PPO training with one worker process per env |
| `scripts/evaluate.py` | runs a trained policy on seeded episodes |
| `scripts/drive.py` | viewer with keyboard, scripted controller or policy driving |
| `scripts/view_layout.py` | viewer for a layout |
| `assets/world.xml` | ground, lights and sky |

## Training output

A run folder has `progress.csv` (one row per rollout), `settings.json` (the command line flags), `checkpoints/`, `model.zip` and `vecnormalize.pkl`.

The `task/` and `terms/` columns are averages over the last 100 episodes:

| Column | Meaning |
|---|---|
| `task/success`, `timeout`, `out_of_bounds`, `tipped` | share of episodes with each outcome |
| `task/deposited_share` | share deposited at the end of the episode |
| `task/best_deposited_share` | highest share deposited during the episode |
| `task/largest_load` | most materials on the rover at once |
| `task/episodes_with_a_load` | share of episodes that picked something up |
| `task/closest_to_pile` | closest the rover got to the pile, in metres |
| `task/steps_loaded` | steps with something on the rover |
| `terms/<name>` | each reward term summed over the episode |

A shaping term sums to its last potential minus its first. On a `success` the last potential is zero, so `terms/reach` is negative.

`python -m scripts.evaluate runs/ppo --checkpoint 2000000` loads a checkpoint. `--stochastic` samples actions ("with noise" in RESULTS.md).

## Env

```python
import gymnasium as gym
import envs

env = gym.make("Emergence-v0")
obs, info = env.reset(seed=0)
```

Settings are in `TaskConfig` (`envs/env.py`), `RobotConfig` and `MaterialConfig` (`simulation/`). Resting material sleeps by default, `sleep_tolerance=None` turns that off.

Actions (4 values, -1 to 1):

- 0, 1: left and right wheel speed
- 2: carry if > 0, picks up loose materials within 0.2 m (up to 104), not the ones already on a target
- 3: deposit if > 0, dumps the load behind the rover, only works 8 cm inside a target

Observation (28 values). Vectors are in the rover frame and divided by the arena diagonal.

| Index | Meaning |
|---|---|
| 0-3 | velocity and yaw rate |
| 4-6 | gravity direction |
| 7-9 | centre of the materials left, last seen by the camera |
| 10-13 | previous action |
| 14 | carried share |
| 15-17 | nearest seen target edge from the dump point, negative inside |
| 18 | deposited share |
| 19-21 | nearest material last seen by the camera |
| 22-24 | nearest arena edge |
| 25-27 | materials in view, time since materials were seen, target seen |

7-9 and 19-21 are zero when the rover is full or nothing is left. `TaskConfig(full_view=True)` removes the camera (25 values).

Episodes end with `success` (+1), `tipped` or `out_of_bounds` (-1), or `timeout` after 90 s. The rest of the reward is shaping, see `info["reward_terms"]`. `info["task"]` counts the materials by state.

Results are in [RESULTS.md](RESULTS.md).

## Reward

`success` gives +1, `tipped` and `out_of_bounds` give -1. The rest is shaping from four potentials. Each step is rewarded with the change in each potential.

| Term | Potential | Weight |
|---|---|---|
| `reach` | how close the rover is to each material still to pick up, summed | `approach_potential` 0.125 |
| `carried` | share of the materials on the rover | `carried_potential` 0.25 |
| `haul` | share on the rover x how far along the trip to the nearest target | `approach_potential` 0.125 |
| `placed` | share of the materials on a target | `placed_potential` 0.5 |

- All four are divided by the number of materials, so the weights are the most each term can reach.
- `reach` shrinks as the rover fills up and only counts materials not yet on a target.
- A material gives up to 0.125 at the pile, 0.25 on the rover and 0.5 on a target, so each stage is worth more than the one before.
- The trip length for `haul` is the distance from the pile to the nearest target plus `haul_margin`.
- `placed` counts materials still moving. Success only counts materials at rest.
- Potentials are set to zero when an episode terminates. `TaskConfig.discount` is the discount inside the shaping and is separate from PPO's `GAMMA` in `scripts/train.py`.

## Seeds

Each seed picks the layout of each episode (road/base/landing pad/rover/regolith locations). Each seed is deterministic.

- `env.reset(seed=3)` builds arena 3. `env.reset()` with no seed gives the next random arena.
- `view_layout --seed 3` shows arena 3.
- `drive` starts on `--seed` and Enter goes to the next number.
- `evaluate --seed 100 --episodes 20` tests arenas 100 to 119.
- `train --seed 0` gives the first worker seed 0, the next worker seed 1, and so on. After its first episode each worker keeps getting new random arenas.

## Known issues / not done

- camera policy is worse without noise (297/380, 374/380 with noise): it spins in place, leaves the arena or only deposits part of the load
- `scripts.train` can't turn the camera off, so the `full_view` results can't be rerun
- camera mount and tilt are placeholders, no occlusion or range limit
- placeholder rover with direct carry and deposit
