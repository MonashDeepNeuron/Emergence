# Results

Timings are on a Ryzen 7 7800X3D.

## Training

125 materials, 5M steps, `full_view`:

| Training seed | Steps to 80% in training | Last million steps | New seeds, no noise | Hours |
|---|---|---|---|---|
| 0 | 1.8M | 99.8% | 19/20 | 2.2 |
| 1 | 2.3M | 98.4% | 20/20 | 2.2 |
| 2 | 1.4M | 99.5% | 20/20 | 2.3 |
| 3 | 1.2M | 99.2% | 18/20 | 2.5 |
| 4 | 3.1M | 95.2% | 19/20 | 1.8 |

The policy takes 104 materials to a target in one trip. Without noise it is worse early on, 52/100 at 2M steps and 96/100 at 5M. Removing the full-rover obs change or the deposit margin drops training success from 95% to 5-41%. 27 materials: 20/20 after 2M steps.

Camera observation, 19 seeds:

| Training seed | New seeds, no noise | New seeds, with noise |
|---|---|---|
| 0 | 16/20 | 20/20 |
| 1 | 12/20 | 19/20 |
| 2 | 14/20 | 20/20 |
| 3 | 20/20 | 20/20 |
| 4 | 18/20 | 20/20 |
| 5 | 17/20 | 20/20 |
| 6 | 19/20 | 20/20 |
| 7 | 19/20 | 20/20 |
| 8 | 17/20 | 20/20 |
| 9 | 12/20 | 19/20 |
| 10 | 13/20 | 20/20 |
| 11 | 14/20 | 19/20 |
| 12 | 13/20 | 20/20 |
| 13 | 8/20 | 20/20 |
| 14 | 17/20 | 19/20 |
| 15 | 17/20 | 19/20 |
| 16 | 16/20 | 20/20 |
| 17 | 18/20 | 20/20 |
| 18 | 17/20 | 19/20 |

## Speed

Scripted controller, seeds 0-2.

| | default | sleeping off |
|---|---|---|
| env step | 7-13 ms | 70-83 ms |
| reset | 3-4 s, sometimes 6-8 s | 4-16 s |
| 8 workers, random actions | about 3,000 steps/s | about 50 steps/s |

Training runs, 5M steps, 16 envs, seed 0, `ent_coef` 0 and `learning_rate` 3e-4:

| | steps/s | Hours | Steps to 80% in training |
|---|---|---|---|
| SB3 `SubprocVecEnv` | 139 | 10.0 | 1.3M |
| worker processes | 776 | 1.8 | 3.1M |

One run each, so the extra steps could just be the seed.

## Values tried

| Setting | Tried | What happened | Now |
|---|---|---|---|
| `sleep_tolerance` | off | about 7x slower, the pile keeps creeping | 0.01 |
| `sleep_tolerance` | 0.005, 0.02 | pile never sleeps, or freezes before it slumps | 0.01 |
| `settle_timeout` | 3 s | piles often not settled | 10 s |
| materials | 64, 27 | about 4x and 10x faster, pile too flat | 125 |
| timestep | 0.005, 0.01 | about 2x faster, pile jitters or no solver margin | 0.002 |
| `discount` | 0.999 | didn't train (4 runs) | 1 |
| `deposit_margin` | 0 | half the load falls off the edge, 6/20 | 0.08 |
| carry | any loose material | rover takes its own load back off the target | not materials on a target |
| deposit | anywhere | rover drops the material straight back next to the pile | only on a target |
| obs for a full rover | still points at the pile | rover loads up and stays at the pile | zero |
| arena edge obs | missing | up to 31% of episodes out of bounds | obs 22-24 |
| `n_steps`, `batch_size` | 2048, 64 | no deposits in 1M steps | 512, 256 |
| resets | inside the episode loop | 129 steps/s with 16 envs, half the time in resets | next episode reset in the background, 227 steps/s |
| sampling | envs stepping together | 5M steps took 10 hours | one process per env, about 2 hours |
| `ent_coef`, `learning_rate` | 0, 3e-4 | 1 of 3 seeds trained | 0.01, 1e-4 |
