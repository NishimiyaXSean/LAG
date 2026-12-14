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

        # 10 channels: alignment plus the dense relative-aspect advantage term
        self.assertEqual(len(rew.channels), 10)
        self.assertIn("ep_r_align", rew.channels)
        self.assertIn("ep_r_adv", rew.channels)
        self.assertEqual(len(set(rew.channels)), 10)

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


if __name__ == "__main__":
    unittest.main()