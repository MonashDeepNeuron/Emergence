## how to run (from rl_env/)

```
../.venv/bin/python -m unittest test_env -v                     # env tests
../.venv/bin/python baselines.py --episodes 10                  # scripted + random baselines on every training layout
../.venv/bin/python train.py --run multi --steps 5000000        # PPO on all layout_train_<n>_*.xml -> runs/multi/
../.venv/bin/python train.py --run multi --test --episodes 10   # task metrics per layout
../.venv/bin/mjpython train.py --run multi --watch              # viewer (macOS needs mjpython)
```

a run folder has `config.json`, `best_model.zip` (best by completion rate, then fill, then episode length),
`final_model.zip`, `eval_history.json`, `logs/progress.csv` (includes `reward/<term>` per-episode totals and `eval/*` task metrics).

## the task

**Moving:** FORWARD moves 0.05 m, LEFT / RIGHT turn 90 degrees, so the rover is always on a 0.05 m grid facing E / N / W / S.
It drives over blocks and pads (no collisions). FORWARD out of the arena is blocked.

**Picking up and dropping:** both use the same reach window, measured from the rover centre: the block / cell must be
at least 0.3 m ahead (in front of the face) and at most 0.55 m away. PICK takes the nearest free block in the window,
DROP puts the carried block on the nearest empty cell in the window.

**Start:** random grid position (rover body inside the arena) and heading, from `reset(seed=...)`. `RoverEnv(random_start=False)` uses the XML pose.

**Step budget:** at every reset the env plans one feasible route from the start pose (cheapest block -> cheapest empty cell -> ...,
every leg an exact L-shaped drive) and allows 2x its length. `baselines.py`'s scripted controller drives exactly that route.

**Rewards** (all terms in [-1, 1] except the completion bonuses):

| term | value |
|---|---|
| every step | -0.005 |
| FORWARD blocked by the arena edge | -0.1 |
| pick / drop success | +0.5 / +1.0 |
| pick / drop fail | -0.05 / -0.05 |
| pad complete | +2 |
| all cells filled | +10 |
| shaping | GAMMA * phi(s') - phi(s), phi = -(remaining distance of the current pick -> drop trip from the reach point) / 12 m, in [-1, 0] |

the shaping is potential based with PPO's gamma, so it doesn't change the best policy. GAMMA lives in env.py and train.py uses it.

**Observation:** `map` (8 x 65 x 90, 0.2 m per pixel, world aligned): empty cells, filled cells, free blocks, material zone, arena,
rover footprint, rover reach window, current shaping goal. `vector` (17): heading, carrying, can pick, can drop,
nearest free block and nearest empty cell in the rover frame (+ in view flag), shaping goal zoomed on the reach window,
material zone centre in the rover frame, filled fraction, time left.

## layout rules

1. layout.
    a. the pad size must be a multiple of the block size (0.2 m), otherwise the cells don't line up with the pad.
    b. only rectangle target pads. any number of pads, with different sizes.
    c. the name for rect target pads must start with **"target_pad_"**, blocks with **"mat_"**, plus geoms "arena" and "material_zone".
    d. every layout must fit in the map area (MAP_HALF_LEN in env.py, the EMERGENCE arena), and every target cell needs its own map pixel.
    e. there must be at least as many blocks as target cells.

2. ai
    a. parts from claude and chatGPT: the CNN observation, multi-layout training, the step budget / scripted baseline,
       the potential-based shaping and the evaluation code.

3. limitations
    a. the limitations mentioned in layout.
    b. the rover can NAUWT avoid crossing the materials (no collisions), this is something to be fixed.
    c. distances in the vector are clipped at 10 m and the shaping at 12 m, fine for the training layouts, coarse on EMERGENCE.
