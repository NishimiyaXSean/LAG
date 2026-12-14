"""Per-step behavioural trace of a checkpoint on Stage C: distance / AO / TA / energy.

Read-only diagnostic. Does not train, does not write into any run directory.
Usage: python scripts/diag_trace_policy.py <run_dir> <ckpt> [episodes] [stage]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.ppo.ppo_policy import PPOPolicy
from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv
from scripts.eval_checkpoint_gate import build_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--scenario", default="1v1/NoWeapon/vsBaseline_p2_adv")
    ap.add_argument("--stage", default="C")
    ap.add_argument("--seeds", default="50000,50001")
    ap.add_argument("--every", type=int, default=50)
    opts = ap.parse_args()

    torch.set_num_threads(1)
    args = build_args(opts.scenario, 1)
    env = SingleCombatAdvEnv(opts.scenario)
    policy = PPOPolicy(args, env.observation_space, env.action_space, device=torch.device("cpu"))
    raw = torch.load(opts.run_dir / opts.ckpt, map_location="cpu")
    policy.actor.load_state_dict(raw["actor"] if isinstance(raw, dict) and "actor" in raw else raw)
    policy.prep_rollout()

    for seed_s in opts.seeds.split(","):
        seed = int(seed_s)
        rot = float(np.random.default_rng(seed).uniform(0.0, 360.0))
        env.set_eval_init(seed=seed, swap=False, stage=opts.stage, rot_deg=rot)
        env._create_records = False
        obs = env.reset()
        env.clear_eval_init()
        rnn = np.zeros((env.num_agents, args.recurrent_hidden_layers, args.recurrent_hidden_size), dtype=np.float32)
        masks = np.ones((env.num_agents, 1), dtype=np.float32)
        ego_id = env.task.ego_id
        rows = []
        print(f"\n=== seed={seed} stage={opts.stage} rot={rot:.1f} deg ===")
        print("  t(s)  dist(m)   AO    TA   altE  altO  vcE  vcO   dEs(m)  s_geom   r")
        k = 0
        while True:
            with torch.no_grad():
                actions, rnn = policy.act(obs, rnn, masks, deterministic=True)
            obs, rewards, dones, info = env.step(actions.detach().cpu().numpy())
            g = env.task.combat_reward.last_geom[ego_id]
            sim_e, sim_o = env.agents[ego_id], env.agents[env.task.enm_id]
            alt_e = float(sim_e.get_property_value(c.position_h_sl_m))
            alt_o = float(sim_o.get_property_value(c.position_h_sl_m))
            rows.append((g["distance_m"], g["ao_deg"], g["ta_deg"], alt_e, alt_o,
                         g["ego_speed_mps"], g["opp_speed_mps"], g["delta_es_m"], g["s_geom"]))
            if k % opts.every == 0:
                print("  %5.1f  %7.0f  %4.0f  %4.0f  %5.0f %5.0f %5.0f %5.0f  %+7.0f  %+6.3f  %+6.2f" % (
                    k * 0.2, g["distance_m"], g["ao_deg"], g["ta_deg"], alt_e, alt_o,
                    g["ego_speed_mps"], g["opp_speed_mps"], g["delta_es_m"], g["s_geom"], float(rewards[0, 0])))
            k += 1
            if np.all(dones):
                break
        a = np.array(rows)
        d, ao, ta, ae, ari, ve, vo, des, sg = a.T
        print("  --- summary: steps=%d dur=%.0fs | dist min/mean/max %.0f/%.0f/%.0f m" % (
            len(a), len(a) * 0.2, d.min(), d.mean(), d.max()))
        print("      AO mean %.1f | TA mean %.1f | frac AO<30 %.3f | frac TA<60 %.3f | frac in band(300-3000,AO<30,TA<60) %.3f" % (
            ao.mean(), ta.mean(), (ao < 30).mean(), (ta < 60).mean(),
            ((d >= 300) & (d <= 3000) & (ao < 30) & (ta < 60)).mean()))
        print("      alt ego mean %.0f | vc ego mean %.0f | dEs mean %+.0f | cum s_geom %+.0f | frames AO>150 %.3f" % (
            ae.mean(), ve.mean(), des.mean(), sg.sum(), (ao > 150).mean()))
        print("      terminal info: %s" % {k2: info.get(k2) for k2 in
              ("done_reason", "crash_reason", "episode_steps", "advantage_win", "advantage_draw", "tail_tracking_ratio", "mean_ata_deg")})
    env.close()


if __name__ == "__main__":
    main()
