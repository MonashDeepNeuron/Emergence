"""
environment tests. run from rl_env/:
  ../.venv/bin/python -m unittest test_env -v
"""
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from baselines import scripted_action
from env import (CH_EMPTY_CELL, CH_GOAL, CH_MATERIAL, CH_OCCUPIED_CELL, CH_REACH, CH_ROVER, COMPLETE, DROP, DROP_SUCCESS, FORWARD, GAMMA, LEFT, PAD_COMPLETE, PICK, REWARD_PARTS, RIGHT, SHAPING_DIST,
                 HEADINGS, MAP_H, MAP_W, N_MAP_CHANNELS, N_VECTOR, PIXEL_X, PIXEL_Y, STEP, STEP_COST, VECTOR_SCALE,
                 TRAIN_LAYOUTS, RoverEnv, _map_index)
from stable_baselines3.common.env_checker import check_env

ASSETS = Path(__file__).parent / "assets"
# (layout, pads, target cells)
LAYOUTS = [
    (ASSETS / "layout_train_1.xml", 1, 15),
    (ASSETS / "layout_train_2_1.xml", 2, 24),
    (ASSETS / "layout_train_2_2.xml", 2, 60),
    (ASSETS / "layout_train_3_1.xml", 3, 33),
    (ASSETS / "layout_train_4_1.xml", 4, 41),
    (ASSETS / "layout_train_4_2.xml", 4, 52),
    (ASSETS / "layout_train_5_1.xml", 5, 48),
    (ASSETS / "layout_train_5_2.xml", 5, 57),
    (ASSETS / "layout_train_EMERGENCE.xml", 37, 380),
]
PAD_0_LINE = '<geom name="target_pad_" class="marker" pos="1.8 0 0.002" size="0.5 0.3 0.001"/>'


def modified_layout(tmp_dir, old, new):
    """copy of layout_train_1.xml with one string replaced"""
    text = (ASSETS / "layout_train_1.xml").read_text()
    assert old in text
    path = Path(tmp_dir) / "layout_test.xml"
    path.write_text(text.replace(old, new))
    return path


def face(env, x, y, distance, heading = 0):
    """put the rover `distance` m behind (x, y), facing it"""
    dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][heading]
    env.roby.place(x - distance * dx, y - distance * dy, heading)


def run_scripted(env, seed):
    env.reset(seed = seed)
    while True:
        _, _, terminated, truncated, info = env.step(scripted_action(env))
        if terminated or truncated:
            return terminated, info


class TestLayouts(unittest.TestCase):
    def test_check_env(self):
        for layout, _, _ in LAYOUTS:
            with self.subTest(layout = layout.stem), warnings.catch_warnings():
                warnings.simplefilter("error") # any SB3 warning fails the test
                check_env(RoverEnv(layout = layout))

    def test_pad_and_cell_counts(self):
        for layout, n_pads, n_cells in LAYOUTS:
            with self.subTest(layout = layout.stem):
                env = RoverEnv(layout = layout)
                self.assertEqual(len(env.target_pad_infos), n_pads)
                self.assertEqual(len(env.cells), n_cells)
                self.assertEqual(len(set(env.cell_pixels)), n_cells) # one pixel per cell

    def test_invalid_pad_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = modified_layout(tmp, 'size="0.5 0.3 0.001"', 'size="0.55 0.3 0.001"')
            with self.assertRaisesRegex(ValueError, "whole multiple"):
                RoverEnv(layout = path)

    def test_not_enough_material(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = modified_layout(tmp, 'size="0.5 0.3 0.001"', 'size="1.0 0.6 0.001"') # 60 cells, 20 blocks
            with self.assertRaisesRegex(ValueError, "not enough"):
                RoverEnv(layout = path)

    def test_unsupported_arena(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = modified_layout(tmp, 'size="4 4 0.001"', 'size="10 10 0.001"')
            with self.assertRaisesRegex(ValueError, "unsupported layout"):
                RoverEnv(layout = path)

    def test_target_cells_need_unique_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            # extra 1-cell pad half a block off pad 0's cell (1.4, -0.2), so both land on one pixel
            path = modified_layout(tmp, PAD_0_LINE, PAD_0_LINE +
                                   '<geom name="target_pad_1" class="marker" pos="1.5 -0.2 0.002" size="0.1 0.1 0.001"/>')
            with self.assertRaisesRegex(ValueError, "same map cell"):
                RoverEnv(layout = path)


class TestMechanics(unittest.TestCase):
    def setUp(self):
        self.env = RoverEnv(layout = ASSETS / "layout_train_2_1.xml")
        self.env.reset(seed = 0)

    def test_motion_is_exact(self):
        env = self.env
        env.roby.place(0, 0, 1)
        for _ in range(400): # 4 x (100 forward + 1 left): back to the start with no drift
            for _ in range(100):
                env.step(FORWARD)
            env.step(LEFT)
        self.assertEqual((env.roby.ix, env.roby.iy, env.roby.heading), (0, 0, 1))
        env.step(RIGHT)
        self.assertEqual(env.roby.heading, 0)

    def test_arena_blocks_the_move(self):
        env = self.env
        (cx, _), (hx, _) = env.arena_info
        env.roby.place(cx + hx, 0, 0) # on the east edge facing east
        before = (env.roby.ix, env.roby.iy)
        env.step(FORWARD)
        self.assertEqual((env.roby.ix, env.roby.iy), before)

    def test_reach_window_boundaries(self):
        # same rule for pick and drop: ahead in [0.3, 0.55] and distance <= 0.55
        env = self.env
        env.block_free[1:] = False # only block 0 and cell 0 left, so neighbours can't be the thing in reach
        env.cell_empty[1:] = False
        bx, by = env.block_start_xy[0]
        cx, cy = env.cell_xy[0]
        for distance, ok in [(0.25, False), (0.3, True), (0.4, True), (0.55, True), (0.6, False)]:
            for heading in range(4):
                with self.subTest(distance = distance, heading = heading):
                    env.carried = None
                    face(env, bx, by, distance, heading)
                    self.assertEqual(env.can_pick, ok)
                    env.carried = 1 # any block, only the flag matters for can_drop
                    face(env, cx, cy, distance, heading)
                    self.assertEqual(env.can_drop, ok)
        env.carried = None
        # sideways: ahead 0.3, side 0.45 -> distance 0.54 is in, side 0.5 -> 0.58 is out
        env.roby.place(bx - 0.3, by - 0.45, 0)
        self.assertTrue(env.can_pick)
        env.roby.place(bx - 0.3, by - 0.5, 0)
        self.assertFalse(env.can_pick)
        # a block beside or under the rover is NOT in reach
        env.roby.place(bx, by - 0.4, 0)
        self.assertFalse(env.can_pick)

    def test_pick_drop_state_and_reset(self):
        env = self.env
        bx, by = env.block_start_xy[0]
        face(env, bx, by, 0.4)
        _, _, _, _, info = env.step(PICK)
        self.assertEqual(env.carried, 0)
        self.assertFalse(env.block_free[0])
        self.assertEqual((info["picks"], info["failed_picks"]), (1, 0))
        env.step(PICK) # already carrying
        self.assertEqual(env.counts["failed_picks"], 1)

        cx, cy = env.cell_xy[0]
        face(env, cx, cy, 0.4)
        _, _, terminated, _, info = env.step(DROP)
        self.assertIsNone(env.carried)
        self.assertFalse(env.cell_empty[0])
        self.assertEqual(env.placed, {0: 0})
        self.assertEqual((info["drops"], info["filled"]), (1, 1))
        self.assertFalse(terminated)
        env.step(DROP) # nothing to drop
        self.assertEqual(env.counts["failed_drops"], 1)

        env.sync_mujoco() # MuJoCo shows the block on the cell
        np.testing.assert_allclose(env.data.xpos[env.block_ids[0]][:2], (cx, cy), atol = 1e-9)

        env.reset(seed = 0)
        self.assertTrue(env.block_free.all() and env.cell_empty.all())
        self.assertEqual(env.counts, {"picks": 0, "failed_picks": 0, "drops": 0, "failed_drops": 0})
        np.testing.assert_allclose(env.data.xpos[env.block_ids[0]][:2], (bx, by), atol = 1e-9)

    def test_placed_block_cannot_be_picked_or_reused(self):
        env = self.env
        bx, by = env.block_start_xy[0]
        face(env, bx, by, 0.4)
        env.step(PICK)
        cx, cy = env.cell_xy[0]
        face(env, cx, cy, 0.4)
        env.step(DROP)
        face(env, cx, cy, 0.4) # facing the placed block on the filled cell
        env.step(PICK)
        self.assertIsNone(env.carried)

    def test_random_start_is_reproducible_and_valid(self):
        env = self.env
        poses = []
        for seed in range(30):
            env.reset(seed = seed)
            poses.append((env.roby.ix, env.roby.iy, env.roby.heading))
            self.assertTrue(env._in_arena(env.roby.x, env.roby.y))
        env.reset(seed = 3)
        self.assertEqual((env.roby.ix, env.roby.iy, env.roby.heading), poses[3])
        self.assertGreater(len(set(poses)), 25)
        self.assertEqual({p[2] for p in poses}, {0, 1, 2, 3})
        fixed = RoverEnv(layout = ASSETS / "layout_train_2_1.xml", random_start = False)
        self.assertEqual((fixed.roby.ix, fixed.roby.iy, fixed.roby.heading), (0, 0, 1)) # the XML pose, facing north


class TestReward(unittest.TestCase):
    def setUp(self):
        self.env = RoverEnv(layout = ASSETS / "layout_train_2_1.xml")
        self.env.reset(seed = 0)

    def step(self, action):
        """step, return (reward, parts of this step, phi before, phi after, terminated, truncated)"""
        env = self.env
        phi_before, before = env.phi, dict(env.reward_parts)
        _, reward, terminated, truncated, info = env.step(action)
        parts = {k: info["reward_parts"][k] - before[k] for k in before}
        self.assertAlmostEqual(reward, sum(parts.values()), places = 9)
        self.assertAlmostEqual(parts["shaping"], GAMMA * env.phi - phi_before, places = 9)
        self.assertAlmostEqual(env.phi, env.potential(), places = 12)
        return reward, parts, phi_before, env.phi, terminated, truncated

    def test_forward_toward_and_away(self):
        env = self.env
        env.carried, env.block_free[0] = 0, False # carrying, nearest empty cell to the east
        cx, cy = env.cell_xy[0]
        env.roby.place(cx - 2.0, cy, 0)
        env.phi = env.potential()
        _, parts, phi0, phi1, *_ = self.step(FORWARD)
        self.assertAlmostEqual(phi1 - phi0, STEP / SHAPING_DIST, places = 9) # 0.05 m closer
        self.assertGreater(parts["shaping"], 0)
        env.step(LEFT), env.step(LEFT) # face west
        _, parts, *_ = self.step(FORWARD)
        self.assertLess(parts["shaping"], 0)

    def test_turning_toward_the_goal_is_shaped(self):
        env = self.env
        env.carried, env.block_free[0] = 0, False
        cx, cy = env.cell_xy[0]
        env.roby.place(cx - 2.0, cy, 1) # goal to the east, facing north
        env.phi = env.potential()
        _, parts, *_ = self.step(RIGHT) # now facing it
        self.assertGreater(parts["shaping"], 0)
        _, parts, *_ = self.step(RIGHT) # facing south, away again
        self.assertLess(parts["shaping"], 0)

    def test_idling_never_pays(self):
        # worst case: phi = -1, a step that leaves phi unchanged
        self.assertLessEqual(STEP_COST + (GAMMA - 1) * -1.0, 1e-12)

    def test_pickup_is_continuous(self):
        env = self.env
        for block in range(len(env.block_ids)):
            for distance, side in [(0.4, 0.0), (0.3, 0.0), (0.55, 0.0), (0.3, 0.45)]:
                with self.subTest(block = block, distance = distance, side = side):
                    env.reset(seed = 0)
                    env.block_free[:] = False
                    env.block_free[block] = True # the only block, so it is the one in reach
                    bx, by = env.block_start_xy[block]
                    env.roby.place(bx - distance, by - side, 0)
                    env.phi = env.potential()
                    tool_to_block = np.hypot(*(np.array(env.roby.tool) - (bx, by)))
                    _, parts, phi0, phi1, *_ = self.step(PICK)
                    self.assertEqual(env.carried, block)
                    # triangle inequality: the remaining distance can only shrink, by at most 2 x tool -> block
                    self.assertGreaterEqual(phi1, phi0 - 1e-12)
                    self.assertLessEqual(phi1 - phi0, 2 * tool_to_block / SHAPING_DIST + 1e-12)
        # facing a block straight on from 0.4 m (the scripted pick pose): the tool is 0.025 m from it
        self.assertLessEqual(2 * 0.025 / SHAPING_DIST, 0.005)

    def test_drop_dip_is_bounded_and_covered(self):
        env = self.env
        bx, by = env.block_start_xy[0]
        face(env, bx, by, 0.4)
        env.phi = env.potential()
        self.step(PICK)
        cx, cy = env.cell_xy[0]
        face(env, cx, cy, 0.4)
        env.phi = env.potential()
        _, parts, phi0, phi1, terminated, _ = self.step(DROP)
        self.assertFalse(terminated)
        self.assertLess(phi1, phi0) # the next trip starts
        self.assertGreaterEqual(parts["shaping"], -1.0)
        self.assertEqual(parts["drop"], DROP_SUCCESS)
        self.assertGreater(parts["drop"] + parts["shaping"], 0)

    def test_terminal_and_pad_complete(self):
        env = self.env
        pad1 = np.flatnonzero(env.cell_pad == 1)
        env.cell_empty[:] = False
        env.cell_empty[pad1[:2]] = True # two cells of pad 1 left
        env._update_block_to_cell()
        for n, cell in enumerate(pad1[:2]):
            block = int(np.flatnonzero(env.block_free)[0])
            env.block_free[block], env.carried = False, block
            cx, cy = env.cell_xy[cell]
            face(env, cx, cy, 0.4)
            env.phi = env.potential()
            _, parts, phi0, phi1, terminated, truncated = self.step(DROP)
            if n == 0:
                self.assertFalse(terminated)
                self.assertEqual(parts["pad"] + parts["complete"], 0)
            else: # last cell: pad and episode complete, terminal potential is 0
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(phi1, 0.0)
                self.assertAlmostEqual(parts["shaping"], -phi0, places = 12)
                self.assertEqual((parts["pad"], parts["complete"]), (PAD_COMPLETE, COMPLETE))

    def test_truncation_is_not_terminal(self):
        env = self.env
        env.max_steps = env.steps + 1
        _, parts, phi0, phi1, terminated, truncated = self.step(LEFT)
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        self.assertEqual(phi1, env.potential()) # not forced to 0: the episode is cut, not finished
        self.assertLess(phi1, 0)

    def test_discounted_shaping_telescopes(self):
        # sum_t GAMMA^t F_t = GAMMA^T phi(s_T) - phi(s_0): what makes the shaping policy-invariant
        env = RoverEnv(layout = ASSETS / "layout_train_1.xml")
        env.reset(seed = 1)
        phi0, total, discount, done = env.phi, 0.0, 1.0, False
        while not done:
            before = env.reward_parts["shaping"]
            _, _, terminated, truncated, info = env.step(scripted_action(env))
            total += discount * (info["reward_parts"]["shaping"] - before)
            discount *= GAMMA
            done = terminated or truncated
        self.assertTrue(terminated)
        self.assertAlmostEqual(total, discount * 0.0 - phi0, places = 9)

    def test_every_term_is_bounded(self):
        # all terms except the completion bonuses stay in [-1, 1], under scripted and random play
        rng = np.random.default_rng(0)
        for layout in TRAIN_LAYOUTS[:3]:
            env = RoverEnv(layout = layout)
            for policy in (scripted_action, lambda e: int(rng.integers(5))):
                env.reset(seed = 0)
                for _ in range(3000):
                    before = dict(env.reward_parts)
                    _, _, terminated, truncated, info = env.step(policy(env))
                    for key in REWARD_PARTS:
                        value = info["reward_parts"][key] - before[key]
                        if key not in ("pad", "complete"):
                            self.assertLessEqual(abs(value), 1.0 + 1e-9, key)
                    if terminated or truncated:
                        break


class TestObservation(unittest.TestCase):
    def test_shapes_and_space_on_every_layout(self):
        rng = np.random.default_rng(0)
        for layout, _, n_cells in LAYOUTS:
            with self.subTest(layout = layout.stem):
                env = RoverEnv(layout = layout)
                obs, _ = env.reset(seed = 0)
                self.assertEqual(obs["map"].shape, (N_MAP_CHANNELS, MAP_H, MAP_W))
                self.assertEqual(obs["vector"].shape, (N_VECTOR,))
                self.assertEqual(env.observation_space, RoverEnv(layout = LAYOUTS[0][0]).observation_space)
                for _ in range(300):
                    obs, *_ = env.step(int(rng.integers(5)))
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertTrue(set(np.unique(obs["map"])) <= {0, 255})

    def test_map_contents(self):
        env = RoverEnv(layout = ASSETS / "layout_train_2_1.xml")
        obs, _ = env.reset(seed = 0)
        grid = obs["map"] > 0
        self.assertEqual(grid[CH_EMPTY_CELL].sum(), len(env.cells))
        self.assertEqual(grid[CH_OCCUPIED_CELL].sum(), 0)
        self.assertEqual(grid[CH_MATERIAL].sum(), len(env.block_ids))
        self.assertEqual(grid[CH_GOAL].sum(), 1)
        self.assertTrue(grid[CH_ROVER][_map_index(env.roby.x, env.roby.y)])
        # the reach window is in front of the rover: every reach pixel has ahead >= 0.3
        rows, cols = np.nonzero(grid[CH_REACH])
        self.assertGreater(len(rows), 0)
        ahead, _ = env.roby.to_local(PIXEL_X[cols], PIXEL_Y[rows])
        self.assertTrue((ahead >= 0.3 - 1e-9).all())
        # goal: a free block when empty-handed, an empty cell when carrying
        row, col = np.argwhere(grid[CH_GOAL])[0]
        self.assertTrue(grid[CH_MATERIAL, row, col])
        bx, by = env.block_start_xy[0]
        face(env, bx, by, 0.4)
        obs, *_ = env.step(PICK)
        grid = obs["map"] > 0
        row, col = np.argwhere(grid[CH_GOAL])[0]
        self.assertTrue(grid[CH_EMPTY_CELL, row, col])
        self.assertFalse(grid[CH_MATERIAL][env.block_rows[0], env.block_cols[0]]) # the carried block is gone

    def test_vector_is_in_the_rover_frame(self):
        env = RoverEnv(layout = ASSETS / "layout_train_2_1.xml")
        env.reset(seed = 0)
        env.block_free[1:] = False # one block left, 1 m from the rover
        bx, by = env.block_start_xy[0]
        for heading, (ahead, side) in enumerate([(1, 0), (0, -1), (-1, 0), (0, 1)]):
            with self.subTest(heading = heading):
                env.roby.place(bx - 1.0, by, heading)
                env._update_goal()
                v = env._get_observation()["vector"]
                np.testing.assert_allclose(v[0:2], HEADINGS[heading])
                np.testing.assert_allclose(v[5:7], [ahead / VECTOR_SCALE, side / VECTOR_SCALE], atol = 1e-6)
                self.assertEqual(v[7], 1.0 if heading in (0, 1, 3) else 0.0) # behind the rover -> not in view
        face(env, bx, by, 0.4)
        v = env._get_observation()["vector"]
        self.assertEqual(tuple(v[2:5]), (0.0, 1.0, 0.0)) # not carrying, can pick, can't drop
        np.testing.assert_allclose(v[11:13], [0.4 / 0.55, 0.0], atol = 1e-6) # goal zoomed on the reach window

    def test_time_left_and_filled(self):
        env = RoverEnv(layout = ASSETS / "layout_train_1.xml")
        obs, _ = env.reset(seed = 0)
        self.assertEqual(obs["vector"][16], 1.0)
        obs, *_ = env.step(LEFT)
        self.assertAlmostEqual(float(obs["vector"][16]), 1 - 1 / env.max_steps, places = 6)
        self.assertEqual(obs["vector"][15], 0.0)


class TestSolvable(unittest.TestCase):
    def test_scripted_completes_every_layout_on_the_planned_route(self):
        # the step budget is BUDGET_SLACK x the planned route; the scripted baseline drives exactly that route
        for layout in TRAIN_LAYOUTS:
            env = RoverEnv(layout = layout)
            for seed in range(3):
                with self.subTest(layout = layout.stem, seed = seed):
                    terminated, info = run_scripted(env, seed)
                    self.assertTrue(terminated)
                    self.assertEqual(info["filled"], len(env.cells))
                    self.assertEqual(env.steps, env.route_steps)
                    self.assertGreaterEqual(env.max_steps, 2 * env.route_steps)
                    self.assertEqual(info["failed_picks"] + info["failed_drops"], 0)


if __name__ == "__main__":
    unittest.main()


class TestPolicy(unittest.TestCase):
    def test_extractor_and_one_model_for_every_layout(self):
        import torch as th
        from stable_baselines3 import PPO

        from features import RoverFeaturesExtractor

        env = RoverEnv(layout = ASSETS / "layout_train_1.xml")
        model = PPO("MultiInputPolicy", env, policy_kwargs = {"features_extractor_class": RoverFeaturesExtractor},
                    n_steps = 64, batch_size = 64, n_epochs = 1, device = "cpu", seed = 0)
        model.learn(64)
        extractor = model.policy.features_extractor
        self.assertEqual(extractor.features_dim, 128 + 64)
        self.assertLess(sum(p.numel() for p in extractor.parameters()), 200_000)

        seen = [] # the CNN gets the map divided by 255 exactly once
        extractor.cnn.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0]))
        obs_tensor, _ = model.policy.obs_to_tensor(env.reset(seed = 0)[0])
        with th.no_grad():
            features = model.policy.extract_features(obs_tensor, extractor) # type: ignore
        self.assertEqual(float(seen[0].max()), 1.0)
        self.assertEqual(tuple(features.shape), (1, 128 + 64))

        for layout, _, _ in LAYOUTS: # layouts with different pad / cell counts share one model
            obs, _ = RoverEnv(layout = layout).reset(seed = 0)
            self.assertIn(int(model.predict(obs, deterministic = True)[0]), range(5))


class TestTrainingWorkflow(unittest.TestCase):
    def test_train_eval_save_load(self):
        from unittest import mock

        import env as env_module
        import train
        from evaluate import evaluate, model_policy

        layouts = [ASSETS / "layout_train_1.xml"]
        tiny = train.PPO_CONFIG | {"n_steps": 32, "batch_size": 32, "n_epochs": 1}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
                train, PPO_CONFIG = tiny, N_ENVS = 2, EVAL_FREQ = 64, EVAL_EPISODES = 1), \
                mock.patch.object(env_module, "BUDGET_SLACK", 0.02): # ~35-step episodes, so some finish
            run = Path(tmp) / "run"
            train.train(run, layouts, 128, device = "cpu")
            for name in ("best_model.zip", "final_model.zip", "config.json", "eval_history.json", "logs/progress.csv"):
                self.assertTrue((run / name).exists(), name)
            self.assertEqual(train.run_layouts(run), layouts)
            results = evaluate(model_policy(train.load_model(run, "cpu")), train.run_layouts(run), 1)
            self.assertEqual(set(results), {"layout_train_1", "all"})
            self.assertIn("reward/shaping", (run / "logs/progress.csv").read_text().splitlines()[0])
            with self.assertRaisesRegex(SystemExit, "already has files"): # an old run is never overwritten
                train.train(run, layouts, 128, device = "cpu")

    def test_run_names(self):
        import train
        self.assertEqual(train.run_dir("cnn_a"), train.RUNS_ROOT / "cnn_a")
        for bad in ["../x", "a/b", "", ".hidden"]:
            with self.subTest(name = bad), self.assertRaises(SystemExit):
                train.run_dir(bad)

    def test_evaluation_is_reproducible(self):
        from baselines import random_policy
        from evaluate import evaluate
        layouts = [ASSETS / "layout_train_1.xml"]
        a, b = evaluate(random_policy(0), layouts, 2), evaluate(random_policy(0), layouts, 2)
        self.assertEqual(a, b)
