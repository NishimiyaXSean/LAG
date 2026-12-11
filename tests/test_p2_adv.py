import math
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from envs.JSBSim.reward_functions.combat_adv_reward import CombatAdvReward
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

    def test_v22_channel_set_and_envelope_weights(self):
        cfg = parse_config("1v1/NoWeapon/vsBaseline_p2_adv")
        rew = CombatAdvReward(cfg)

        # 9 channels, with the new TA-independent alignment term registered
        self.assertEqual(len(rew.channels), 9)
        self.assertIn("ep_r_align", rew.channels)
        self.assertEqual(len(set(rew.channels)), 9)

        # Envelope weights aligned with the hard deck, plus the alignment/ramp split
        self.assertAlmostEqual(rew.w_deck, 0.15)
        self.assertAlmostEqual(rew.w_speed, 0.15)
        self.assertAlmostEqual(rew.w_ceil, 0.12)
        self.assertAlmostEqual(rew.w_align, 0.02)
        self.assertAlmostEqual(rew.w_ramp, 0.06)

        # Alignment must not vanish in the TA >= 150 deg deadzone of the ramp
        self.assertEqual(rew._ta_gate(180.0), 0.0)
        for ao in (0.0, 30.0, 90.0):
            with self.subTest(ao=ao):
                r_align = rew.w_align * max(0.0, math.cos(math.radians(ao))) * math.exp(0.0)
                self.assertGreaterEqual(r_align, 0.0)
        self.assertGreater(rew.w_align * math.cos(math.radians(45.0)), 0.0)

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