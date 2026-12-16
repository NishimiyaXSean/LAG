import math
import sys
import types
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from envs.JSBSim.reward_functions.combat_adv_reward import CombatAdvReward
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.utils.flight_geometry import compute_relative_geometry, lla_to_neu, neu_to_lla, rotate_neu_and_heading
from envs.JSBSim.utils.utils import parse_config
from scripts.probe_day5_compat import load_compatible_actor
from gymnasium import spaces


class TestP2AdvGeometryAndReward(unittest.TestCase):
    def test_antisymmetry_and_rotation_invariance(self):
        p_ego = np.array([0.0, 0.0, 6000.0])
        v_ego = np.array([220.0, 30.0, 10.0])
        p_opp = np.array([800.0, 200.0, 6200.0])
        v_opp = np.array([190.0, -40.0, -5.0])

        g1 = compute_relative_geometry(p_ego, v_ego, p_opp, v_opp)
        g2 = compute_relative_geometry(p_opp, v_opp, p_ego, v_ego)
        self.assertAlmostEqual(g1["s_geom"] + g2["s_geom"], 0.0, places=12)
        self.assertAlmostEqual(g1["delta_es_m"] + g2["delta_es_m"], 0.0, places=9)

        # Rotate horizontal positions & velocities by 137 deg clockwise
        theta = math.radians(137.0)
        rot = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                        [math.sin(theta), math.cos(theta), 0.0],
                        [0.0, 0.0, 1.0]])
        g_rot = compute_relative_geometry(rot @ p_ego, rot @ v_ego, rot @ p_opp, rot @ v_opp)
        for k in ("distance_m", "ao_deg", "ta_deg", "s_geom", "delta_es_m"):
            self.assertAlmostEqual(g1[k], g_rot[k], places=9)

        # LLA <-> NEU roundtrip
        lon, lat, alt = neu_to_lla(1234.5, -678.9, 6096.0)
        n, e, u = lla_to_neu(lon, lat, alt)
        self.assertAlmostEqual(n, 1234.5, places=5)
        self.assertAlmostEqual(e, -678.9, places=5)
        self.assertAlmostEqual(u, 6096.0, places=5)

    def test_soft_ta_gate_and_cone_sign_consistency(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        # 1. TA in [150, 180] deg -> zero gradient deadzone
        for ta in (150.0, 165.0, 180.0):
            self.assertEqual(rew._ta_gate(ta), 0.0)

        # 2. Monotonicity in TA [60, 150]
        gates = [rew._ta_gate(ta) for ta in (150.0, 120.0, 90.0, 60.0, 30.0)]
        self.assertEqual(gates, sorted(gates))
        self.assertEqual(gates[-1], 1.0)

        # 3. Inside cone: cone_hold + cone_pbrs > 0 even at worst transition inside cone
        phi_max = rew._cone_potential({"ao_deg": 0.0, "ta_deg": 0.0, "distance_m": 600.0})
        phi_edge = rew._cone_potential({"ao_deg": 29.9, "ta_deg": 59.9, "distance_m": 999.0})
        worst_inside_total = rew.w_cone_hold + rew.w_cone_pbrs * (rew.pbrs_gamma * phi_edge - phi_max)
        self.assertGreater(worst_inside_total, 0.0)

    def test_v24_relative_aspect_advantage_gain(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        class _Sim:
            def __init__(self, lon, lat, alt, vn, ve, vd, cas_ms):
                self.values = {
                    c.position_long_gc_deg: lon,
                    c.position_lat_geod_deg: lat,
                    c.position_h_sl_m: alt,
                    c.velocities_v_north_mps: vn,
                    c.velocities_v_east_mps: ve,
                    c.velocities_v_down_mps: vd,
                    c.velocities_vc_fps: cas_ms / 0.3048,
                    c.velocities_h_dot_fps: 0.0,
                }
                self.is_crash = False
                self.is_shotdown = False

            def get_property_value(self, key):
                return self.values[key]

            def get_property_values(self, keys):
                return [self.values[k] for k in keys]

        def _run(ego_alt, ego_cas, enm_alt, enm_cas, ego_v, enm_v, dist_m=1700.0):
            lat_off = dist_m / 6371000.0 * 180.0 / math.pi
            ego = _Sim(120.0, 60.0, ego_alt, ego_v[0], ego_v[1], 0.0, ego_cas)
            enm = _Sim(120.0, 60.0 + lat_off, enm_alt, enm_v[0], enm_v[1], 0.0, enm_cas)
            env = types.SimpleNamespace(agents={"A0100": ego, "B0100": enm})
            task = types.SimpleNamespace(altitude_limit=2500.0)
            rew.reset(task, env)
            rew.get_reward(task, env, "A0100")
            return dict(rew.totals["A0100"])

        # 1. Pressing in: ego points down the LOS, opponent is beam-on -> positive gain
        press = _run(6096.0, 240.0, 6096.0, 240.0, (240.0, 0.0), (0.0, 240.0))
        self.assertGreater(press["ep_r_adv"], 0.0)

        # 2. Parallel outer-circle trail: equal aspect on both sides -> exactly zero
        parallel = _run(6096.0, 240.0, 6096.0, 240.0, (0.0, 240.0), (0.0, 240.0))
        self.assertAlmostEqual(parallel["ep_r_adv"], 0.0, places=9)

        # 3. Above the ceiling the term must be zero even while pressing in
        above = _run(9500.0, 240.0, 6096.0, 240.0, (240.0, 0.0), (0.0, 240.0))
        self.assertEqual(above["ep_r_adv"], 0.0)

        # 4. Below the calibrated-speed floor the term must be zero
        slow = _run(6096.0, 60.0, 6096.0, 240.0, (240.0, 0.0), (0.0, 240.0))
        self.assertEqual(slow["ep_r_adv"], 0.0)

    def test_v22_channel_set_and_envelope_weights(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        # 11 channels (v2.8): alignment, relative-aspect advantage, PBRS range closure
        self.assertEqual(len(rew.channels), 11)
        self.assertIn("ep_r_align", rew.channels)
        self.assertIn("ep_r_adv", rew.channels)
        self.assertIn("ep_r_close", rew.channels)
        self.assertEqual(len(set(rew.channels)), 11)

        # Envelope weights aligned with the hard deck, plus the alignment/ramp split
        self.assertAlmostEqual(rew.w_deck, 0.15)
        self.assertAlmostEqual(rew.w_speed, 0.15)
        self.assertAlmostEqual(rew.w_ceil, 0.12)
        self.assertAlmostEqual(rew.w_align, 0.04)
        self.assertAlmostEqual(rew.w_adv, 0.08)
        self.assertAlmostEqual(rew.w_ramp, 0.12)

        # Alignment must not vanish in the TA >= 150 deg deadzone of the ramp
        self.assertEqual(rew._ta_gate(180.0), 0.0)
        for ao in (0.0, 30.0, 90.0):
            with self.subTest(ao=ao):
                r_align = rew.w_align * max(0.0, math.cos(math.radians(ao))) * math.exp(0.0)
                self.assertGreaterEqual(r_align, 0.0)
        self.assertGreater(rew.w_align * math.cos(math.radians(45.0)), 0.0)

    def test_v23_hold_corridor_and_gated_energy(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        class _StubSim:
            """Minimal simulator stub exposing only the catalog keys the reward reads."""

            def __init__(self, lon, lat, alt, vn, ve, vd, cas_ms):
                self.values = {
                    c.position_long_gc_deg: lon,
                    c.position_lat_geod_deg: lat,
                    c.position_h_sl_m: alt,
                    c.velocities_v_north_mps: vn,
                    c.velocities_v_east_mps: ve,
                    c.velocities_v_down_mps: vd,
                    c.velocities_vc_fps: cas_ms / 0.3048,
                    c.velocities_h_dot_fps: 0.0,
                }
                self.is_crash = False
                self.is_shotdown = False

            def get_property_value(self, key):
                return self.values[key]

            def get_property_values(self, keys):
                return [self.values[k] for k in keys]

        def _run(ego_alt, ego_cas, ego_v, enm_alt, enm_cas, enm_v, dist_m):
            # NEU airspeed drives delta_es; calibrated airspeed drives the envelope gate
            lat_off = dist_m / 6371000.0 * 180.0 / math.pi
            ego = _StubSim(120.0, 60.0, ego_alt, ego_v, 0.0, 0.0, ego_cas)
            enm = _StubSim(120.0, 60.0 + lat_off, enm_alt, enm_v, 0.0, 0.0, enm_cas)
            env = types.SimpleNamespace(agents={"A0100": ego, "B0100": enm})
            task = types.SimpleNamespace(altitude_limit=2500.0)
            rew.reset(task, env)
            rew.get_reward(task, env, "A0100")
            return dict(rew.totals["A0100"])

        # 1. Tail position at 1700 m (Stage A spawn band) must yield a hold gradient
        t = _run(6096.0, 240.0, 240.0, 6096.0, 240.0, 240.0, 1700.0)
        self.assertGreater(t["ep_r_cone_hold"], 0.0)
        self.assertAlmostEqual(
            t["ep_r_cone_hold"],
            rew.w_cone_hold * math.exp(-((1700.0 - 1200.0) ** 2) / (2.0 * 700.0 ** 2)),
            places=9,
        )

        # 2. Outside the 300-3000 m corridor the hold term must vanish
        far = _run(6096.0, 240.0, 240.0, 6096.0, 240.0, 240.0, 3500.0)
        self.assertEqual(far["ep_r_cone_hold"], 0.0)
        near = _run(6096.0, 240.0, 240.0, 6096.0, 240.0, 240.0, 200.0)
        self.assertEqual(near["ep_r_cone_hold"], 0.0)

        # 3. Valid envelope with positive specific-energy advantage pays out
        valid = _run(6096.0, 240.0, 240.0, 6096.0, 150.0, 150.0, 1700.0)
        self.assertGreater(valid["ep_r_energy"], 0.0)

        # 4. Above the ceiling the energy term must be exactly zero
        above = _run(9500.0, 240.0, 240.0, 6096.0, 150.0, 150.0, 1700.0)
        self.assertEqual(above["ep_r_energy"], 0.0)

        # 5. Below the calibrated-speed floor the energy term must be exactly zero
        slow = _run(6096.0, 60.0, 60.0, 6096.0, 40.0, 40.0, 1700.0)
        self.assertEqual(slow["ep_r_energy"], 0.0)

    def test_15_to_17_zero_padded_policy_equivalence(self):
        args = get_config().parse_args([])
        obs15 = spaces.Box(low=-10, high=10, shape=(15,), dtype=np.float32)
        obs17 = spaces.Box(low=-10, high=10, shape=(17,), dtype=np.float32)
        act = spaces.MultiDiscrete([41, 41, 41, 30])

        pol15 = PPOPolicy(args, obs15, act, device=torch.device("cpu"))
        pol17 = PPOPolicy(args, obs17, act, device=torch.device("cpu"))

        tmp_ckpt = Path("/tmp/test_actor_15d.pt")
        torch.save(pol15.actor.state_dict(), tmp_ckpt)
        load_compatible_actor(pol17, tmp_ckpt)
        tmp_ckpt.unlink(missing_ok=True)

        pol15.prep_rollout()
        pol17.prep_rollout()
        x15 = np.random.default_rng(7).normal(size=(2, 15)).astype(np.float32)
        x17 = np.concatenate([x15, np.ones((2, 2), dtype=np.float32) * 3.14], axis=1)
        rnn = np.zeros((2, args.recurrent_hidden_layers, args.recurrent_hidden_size), dtype=np.float32)
        masks = np.ones((2, 1), dtype=np.float32)

        with torch.no_grad():
            a15, _ = pol15.act(x15, rnn, masks, deterministic=True)
            a17, _ = pol17.act(x17, rnn, masks, deterministic=True)
        self.assertTrue(torch.equal(a15, a17))


    # ------------------------------------------------------------------ v2.8
    def test_v28_energy_and_align_distance_gate_continuity(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        # 1. Analytic gates: C0 continuous across d = 3500 m (no jump, no kink)
        ds = np.linspace(3499.0, 3501.0, 201)
        g_e = np.array([rew._energy_dist_gate(d) for d in ds])
        g_a = np.array([rew._align_dist_gate(d) for d in ds])
        self.assertLess(float(np.max(np.abs(np.diff(g_e)))), 1e-4)
        self.assertLess(float(np.max(np.abs(np.diff(g_a)))), 1e-4)
        self.assertAlmostEqual(rew._energy_dist_gate(3500.0), math.exp(-1.5), places=12)
        self.assertAlmostEqual(rew._align_dist_gate(1500.0), 1.0, places=12)
        # C0 at the knee (2000 m): value continuous (slope kinks to -1/1000 by design)
        h = 1e-4
        self.assertLess(abs(rew._energy_dist_gate(2000.0 - h) - 1.0), 1e-12)
        self.assertLess(abs(rew._energy_dist_gate(2000.0 + h) - 1.0), 1e-4)
        self.assertGreater(rew._energy_dist_gate(2000.0 + h), 0.0)

        # 2. End-to-end: ep_r_energy at 3499 / 3500 / 3501 m changes smoothly
        vals = []
        for d in (3499.0, 3500.0, 3501.0):
            env, task = _v28_stub_env(6096.0, 240.0, 6096.0, 150.0, d)
            rew.reset(task, env)
            rew.get_reward(task, env, "A0100")
            vals.append(float(rew.totals["A0100"]["ep_r_energy"]))
        des = (240.0 ** 2 - 150.0 ** 2) / (2.0 * 9.80665)
        expect = rew.w_energy * math.tanh(des / rew.energy_scale_m) * math.exp(-1.5)
        self.assertAlmostEqual(vals[1], expect, places=9)
        self.assertLess(abs(vals[2] - vals[1]), 5e-6)
        self.assertLess(abs(vals[1] - vals[0]), 5e-6)

    def test_v28_close_pbrs_behaviour(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        # 1. phi_d corners: 1200 m -> 1.0, 5000 m -> 0.0, linear ramp; C0 continuous
        self.assertAlmostEqual(rew._phi_d(1200.0), 1.0, places=12)
        self.assertAlmostEqual(rew._phi_d(5000.0), 0.0, places=12)
        self.assertAlmostEqual(rew._phi_d(3100.0), 0.5, places=12)
        for corner in (1200.0, 5000.0):
            self.assertLess(abs(rew._phi_d(corner - 1e-6) - rew._phi_d(corner)), 1e-5)
            self.assertLess(abs(rew._phi_d(corner + 1e-6) - rew._phi_d(corner)), 1e-5)

        def _seq(dist_list):
            r2 = CombatAdvReward(cfg)
            env, task = _v28_stub_env(6096.0, 240.0, 6096.0, 150.0, dist_list[0])
            r2.reset(task, env)
            out = []
            for i, d in enumerate(dist_list):
                if i > 0:
                    env, task = _v28_stub_env(6096.0, 240.0, 6096.0, 150.0, d)
                r2.get_reward(task, env, "A0100")
                out.append(r2.totals["A0100"]["ep_r_close"])
            return np.array(out)

        # Frozen v2.8 config: close_gamma = 1.0 (undiscounted PBRS, exact Phi_t - Phi_{t-1})
        self.assertAlmostEqual(rew.close_gamma, 1.0, places=12)

        # 2. First step of an episode is exactly zero.
        #    With gamma = 1.0 ANY positive closure is strictly positive per step.
        closing = _seq([2900.0 - 40.0 * i for i in range(11)])
        self.assertEqual(closing[0], 0.0)
        closing_step = np.diff(closing)
        self.assertTrue(np.all(closing_step > 0.0))
        self.assertGreater(float(closing[-1]), 0.0)

        # 2b. Typical slow pursuit closure (20 m/s = 4 m/step) is positive as well and
        #     equals exactly w_close * (phi(d_t) - phi(d_{t-1})).
        slow = _seq([2500.0 - 4.0 * i for i in range(11)])
        self.assertEqual(slow[0], 0.0)
        slow_step = np.diff(slow)
        self.assertTrue(np.all(slow_step > 0.0))
        self.assertAlmostEqual(
            float(slow_step[0]),
            rew.w_close * (rew._phi_d(2500.0 - 4.0) - rew._phi_d(2500.0)),
            places=12)

        # 3. Receding -> strictly negative every step after the first
        receding = _seq([1500.0 + 40.0 * i for i in range(11)])
        self.assertEqual(receding[0], 0.0)
        self.assertTrue(np.all(np.diff(receding) < 0.0))

        # 4. Constant-distance orbit: EXACTLY 0.0 every step (gamma = 1.0)
        const = _seq([1800.0] * 21)          # cumulative totals along the episode
        self.assertEqual(const[0], 0.0)
        self.assertTrue(np.all(np.diff(const) == 0.0))
        self.assertEqual(float(const[-1]), 0.0)

        # 5. Overshoot-and-return loop (200 m/step) back to the same range: exact net 0
        #    (telescoping Phi differences; overshoot never pays)
        loop = _seq([2600.0, 2400.0, 2200.0, 2000.0, 1800.0, 1600.0, 1400.0, 1200.0,
                     1400.0, 1600.0, 1800.0, 2000.0, 2200.0, 2400.0, 2600.0])
        self.assertAlmostEqual(float(loop[-1]), 0.0, places=12)

    def test_v28_corridor_budget_table(self):
        """Single-step magnitude budget inside the 1200-3000 m corridor:
        r_close (PBRS, closing 20 m/s) + r_align + r_cone_hold (AO=10 deg, TA=30 deg)."""
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)
        dd_fast = -200.0 * 0.2  # 200 m/s closure (fast merge): -40 m per 0.2 s step
        dd_slow = -20.0 * 0.2   # 20 m/s closure (typical pursuit): -4 m per 0.2 s step
        print("\n  d(m)  phi_d | r_close@20m/s | r_close@200m/s | r_align | r_cone_hold | sum@200m/s")
        for d in (1200.0, 1500.0, 2000.0, 2500.0, 3000.0):
            r_close_slow = rew.w_close * (rew.close_gamma * rew._phi_d(d + dd_slow) - rew._phi_d(d))
            r_close_fast = rew.w_close * (rew.close_gamma * rew._phi_d(d + dd_fast) - rew._phi_d(d))
            r_align = rew.w_align * math.cos(math.radians(10.0)) * rew._align_dist_gate(d)
            r_hold = rew.w_cone_hold * rew._hold_phi({"distance_m": d, "ao_deg": 10.0, "ta_deg": 30.0})
            self.assertGreater(r_align, 0.0)
            self.assertGreater(r_hold, 0.0)
            if d > 1200.0:
                # gamma = 1.0: both slow and fast closure are strictly positive
                self.assertGreater(r_close_slow, 0.0)
                self.assertGreater(r_close_fast, 0.0)
            else:
                self.assertAlmostEqual(r_close_fast, 0.0, places=12)  # Phi saturated at 1200 m
            print("  %5.0f  %5.3f | %13.6f | %13.6f | %7.6f | %11.6f | %9.6f" % (
                d, rew._phi_d(d), r_close_slow, r_close_fast, r_align, r_hold,
                r_close_fast + r_align + r_hold))

    def test_v28_asym_curriculum_zero_mean_and_mirror_swap(self):
        from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv, sample_asym_bc_pairs
        from envs.JSBSim.utils.flight_geometry import compute_relative_geometry

        env = SingleCombatAdvEnv("1v1/NoWeapon/vsBaseline_p2_adv")
        try:
            # 1. Training sampler: C range +-[300,800] m, zero-mean, 50/50 signs
            env._rng = np.random.default_rng(12345)
            pairs = [env._sample_asym("C") for _ in range(4000)]
            dhs = np.array([p[0] for p in pairs])
            angs = np.array([p[1] for p in pairs])
            self.assertGreaterEqual(float(np.abs(dhs).min()), 300.0 - 1e-9)
            self.assertLessEqual(float(np.abs(dhs).max()), 800.0 + 1e-9)
            self.assertLess(abs(float(dhs.mean())), 25.0)
            self.assertLess(abs(float((dhs > 0).mean()) - 0.5), 0.03)
            self.assertLess(abs(float((angs != 0).mean()) - 0.10), 0.025)
            adv = angs[angs != 0]
            self.assertLess(abs(float((adv > 0).mean()) - 0.5), 0.12)
            # Stage B range +-[300,500] m
            env._rng = np.random.default_rng(777)
            b = np.array([abs(env._sample_asym("B")[0]) for _ in range(2000)])
            self.assertGreaterEqual(float(b.min()), 300.0 - 1e-9)
            self.assertLessEqual(float(b.max()), 500.0 + 1e-9)
            # Stage A never gets an asymmetric injection
            env._rng = np.random.default_rng(11)
            self.assertTrue(all(env._sample_asym("A") == (0.0, 0) for _ in range(50)))

            def _geo(stage, swap, rot, dh, ang, seed=5):
                env._rng = np.random.default_rng(seed)
                env._apply_initial_geometry(stage=stage, swap=swap, rot_deg=rot, dh_m=dh, angle_side=ang)
                a = env._jsbsims[env.ego_ids[0]].init_state
                b_ = env._jsbsims[env.enm_ids[0]].init_state
                return (dict(a), dict(b_)), dict(env.initial_asym)

            # 2. Mirror swap exchanges the entire initial state (geometry, dh, angle side)
            keys = ("ic_long_gc_deg", "ic_lat_geod_deg", "ic_h_sl_ft", "ic_psi_true_deg", "ic_u_fps")
            for stage, dh, ang in (("C", 420.0, 0), ("B", -380.0, 0), ("C", 500.0, 1), ("B", -450.0, -1), ("C", 0.0, 1)):
                s0, m0 = _geo(stage, False, 73.0, dh, ang, seed=101)
                s1, m1 = _geo(stage, True, 73.0, dh, ang, seed=101)
                for k in keys:
                    self.assertAlmostEqual(s0[0][k], s1[1][k], places=6)
                    self.assertAlmostEqual(s0[1][k], s1[0][k], places=6)
                self.assertAlmostEqual(m0["dh_m"], dh, places=6)
                self.assertAlmostEqual(m1["dh_m"], -dh, places=6)
                self.assertEqual(m0["angle_side"], ang)
                self.assertEqual(m1["angle_side"], -ang)
                # altitude split: ego - enemy = dh (default), -dh (swapped)
                self.assertAlmostEqual((s0[0]["ic_h_sl_ft"] - s0[1]["ic_h_sl_ft"]) * 0.3048, dh, places=3)
                self.assertAlmostEqual((s1[0]["ic_h_sl_ft"] - s1[1]["ic_h_sl_ft"]) * 0.3048, -dh, places=3)

            # 3. Angular-advantage opening: AO~0, TA<60, 1200-2200 m; swapped is defensive
            def _relative(st_ego, st_enm):
                pe = lla_to_neu(st_ego["ic_long_gc_deg"], st_ego["ic_lat_geod_deg"], st_ego["ic_h_sl_ft"] * 0.3048)
                po = lla_to_neu(st_enm["ic_long_gc_deg"], st_enm["ic_lat_geod_deg"], st_enm["ic_h_sl_ft"] * 0.3048)

                def _vel(st):
                    psi = math.radians(st["ic_psi_true_deg"])
                    u = st["ic_u_fps"] * 0.3048
                    return np.array([u * math.cos(psi), u * math.sin(psi), 0.0])

                return compute_relative_geometry(pe, _vel(st_ego), po, _vel(st_enm))

            for seed in (202, 303, 404):
                s0, _ = _geo("C", False, 0.0, 0.0, 1, seed=seed)
                g = _relative(s0[0], s0[1])
                self.assertLess(g["ao_deg"], 5.0)
                self.assertLess(g["ta_deg"], 60.0)
                self.assertGreaterEqual(g["distance_m"], 1200.0 - 1e-6)
                self.assertLessEqual(g["distance_m"], 2200.0 + 1e-6)
                s1, _ = _geo("C", True, 0.0, 0.0, 1, seed=seed)
                g1 = _relative(s1[0], s1[1])
                self.assertAlmostEqual(g1["distance_m"], g["distance_m"], places=6)
                self.assertGreater(g1["ta_deg"], 120.0)
                self.assertGreater(g1["ao_deg"], 100.0)

            # 4. Eval/probe pair builder: counts + 10% angle-advantage pairs
            specs = sample_asym_bc_pairs(np.random.default_rng(50000), 16, 16)
            self.assertEqual(len(specs), 32)
            self.assertEqual(sum(1 for _ in specs if _["angle_side"] != 0), 3)
            for sp in specs:
                mag = abs(sp["dh_m"])
                if sp["stage"] == "B":
                    self.assertTrue(300.0 <= mag <= 500.0)
                else:
                    self.assertTrue(300.0 <= mag <= 800.0)
            self.assertEqual(specs[0]["stage"], "B")
            self.assertEqual(specs[-1]["stage"], "C")
            specs12 = sample_asym_bc_pairs(np.random.default_rng(60000), 6, 6)
            self.assertEqual(len(specs12), 12)
            self.assertEqual(sum(1 for _ in specs12 if _["angle_side"] != 0), 1)
        finally:
            env.close()


    def test_routeB_mil_pursue_throttle_cap(self):
        from envs.JSBSim.tasks.singlecombat_task import PursueAgent

        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        self.assertAlmostEqual(float(cfg.pursue_max_throttle), 0.72, places=12)

        mil = PursueAgent(max_throttle=0.72)
        self.assertEqual(mil.max_throttle_idx, 18)
        out29 = mil.normalize_action(np.array([20, 20, 20, 29]))
        out18 = mil.normalize_action(np.array([20, 20, 20, 18]))
        self.assertAlmostEqual(float(out29[3]), 18.0 / 58.0 + 0.4, places=12)
        self.assertAlmostEqual(float(out29[3]), float(out18[3]), places=12)
        self.assertLessEqual(float(out29[3]), 0.72)

        ab = PursueAgent(max_throttle=0.90)
        self.assertEqual(ab.max_throttle_idx, 29)
        self.assertAlmostEqual(float(ab.normalize_action(np.array([20, 20, 20, 29]))[3]), 0.9, places=12)

    def test_v28_sustained_stall_and_steady_drawdown(self):
        from scripts.train_p2_adv import is_stall_episode, steady_max_adjacent_drawdown

        # sustained-stall: min CAS < 95 m/s OR CAS < 110 m/s for >= 25 consecutive steps (5.0 s)
        self.assertTrue(is_stall_episode({"min_airspeed_mps": 94.9, "low_cas_max_streak": 0}))
        self.assertTrue(is_stall_episode({"min_airspeed_mps": 100.0, "low_cas_max_streak": 25}))
        self.assertFalse(is_stall_episode({"min_airspeed_mps": 100.0, "low_cas_max_streak": 24}))
        self.assertFalse(is_stall_episode({"min_airspeed_mps": 120.0, "low_cas_max_streak": 0}))

        # steady-state drawdown window starts strictly after the last rollback step
        h = [0.0, 50.0, -20.0, 40.0, 35.0, 30.0]
        st = [10, 20, 30, 40, 50, 60]
        self.assertAlmostEqual(steady_max_adjacent_drawdown(h, st, []), 70.0, places=12)
        self.assertAlmostEqual(steady_max_adjacent_drawdown(h, st, [30]), 5.0, places=12)
        self.assertAlmostEqual(steady_max_adjacent_drawdown(h, st, [30, 50]), 0.0, places=12)
        self.assertEqual(steady_max_adjacent_drawdown([], [], []), 0.0)


def _v28_stub_env(ego_alt, ego_v, enm_alt, enm_v, dist_m):
    """2-agent reward stub: enemy placed dist_m north of ego, both heading north."""

    class _Sim:
        def __init__(self, alt, v, d_north):
            self.values = {
                c.position_long_gc_deg: 120.0,
                c.position_lat_geod_deg: 60.0 + d_north / 6371000.0 * 180.0 / math.pi,
                c.position_h_sl_m: alt,
                c.velocities_v_north_mps: v,
                c.velocities_v_east_mps: 0.0,
                c.velocities_v_down_mps: 0.0,
                c.velocities_vc_fps: 240.0 / 0.3048,
                c.velocities_h_dot_fps: 0.0,
            }
            self.is_crash = False
            self.is_shotdown = False

        def get_property_value(self, key):
            return self.values[key]

        def get_property_values(self, keys):
            return [self.values[k] for k in keys]

    env = types.SimpleNamespace(agents={"A0100": _Sim(ego_alt, ego_v, 0.0), "B0100": _Sim(enm_alt, enm_v, dist_m)})
    task = types.SimpleNamespace(altitude_limit=2500.0)
    return env, task


if __name__ == "__main__":
    unittest.main()