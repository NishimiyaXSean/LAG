"""Stage A pure-azimuth rotation-invariance probe (read-only, no training).

Loads a saved checkpoint (default: v2.8 1.5M best.pt), keeps the Stage A relative
geometry (ego behind the opponent) fixed per seed, and only rotates BOTH aircraft
around the vertical axis by dpsi in {0, 45, ..., 315} deg. 4 seeds x 8 rotations =
32 episodes. Purpose: separate pure azimuth symmetry from the +-150 m lateral /
angle-advantage semantics that produced the Stage A direction_reward_diff = 24.93.

Usage (WSL Ubuntu, conda lag):
  python scripts/probe_stage_a_rotation.py
  python scripts/probe_stage_a_rotation.py --run-dir <dir> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.ppo.ppo_policy import PPOPolicy
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv
from scripts.eval_checkpoint_gate import build_args

SCENARIO = "1v1/NoWeapon/vsBaseline_p2_adv"
DEFAULT_RUN_DIR = ROOT / "scripts" / "results" / "p2_adv" / "p2-adv-1500000-ikz52x39"
ROTATIONS = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
SEEDS = [60000, 60001, 60002, 60003]
EPS_MAIN = 395.8411268394256
DT = 0.2


def run_episode(env, policy, args, seed, rot_deg):
    env.set_eval_init(seed=int(seed), swap=False, stage="A", rot_deg=float(rot_deg))
    env._create_records = False
    obs = env.reset()
    env.clear_eval_init()
    ego_id = env.task.ego_id
    init_geom = env.task.combat_reward.last_geom.get(ego_id, {})
    rnn = np.zeros((env.num_agents, args.recurrent_hidden_layers, args.recurrent_hidden_size), dtype=np.float32)
    masks = np.ones((env.num_agents, 1), dtype=np.float32)
    total = 0.0
    info = {}
    steps = 0
    while steps < int(env.max_steps) + 5:
        with torch.no_grad():
            actions, rnn = policy.act(obs, rnn, masks, deterministic=True)
        obs, rewards, dones, info = env.step(actions.detach().cpu().numpy())
        total += float(rewards[0, 0])
        steps += 1
        if np.all(dones):
            break
    enemy_crashed = bool(info.get("enemy_crashed", False))
    ego_crashed = bool(info.get("ego_crashed", False))
    delta_s = float(info.get("delta_s_geom", 0.0))

    def win(eps):
        if enemy_crashed:
            return 1
        if ego_crashed:
            return 0
        return int(delta_s > eps)

    return {
        "rot_deg": float(rot_deg),
        "seed": int(seed),
        "reward": float(total),
        "episode_steps": int(info.get("episode_steps", steps)),
        "ego_crashed": ego_crashed,
        "enemy_crashed": enemy_crashed,
        "crash_reason": str(info.get("crash_reason", "none")),
        "tail_tracking_ratio": float(info.get("tail_tracking_ratio", 0.0)),
        "delta_s_geom": delta_s,
        "adv_win_100": win(100.0),
        "adv_win_200": win(200.0),
        "adv_win_395.84": win(EPS_MAIN),
        "min_airspeed_mps": float(info.get("min_airspeed_mps", float("nan"))),
        "init_distance_m": float(init_geom.get("distance_m", float("nan"))),
        "init_ao_deg": float(init_geom.get("ao_deg", float("nan"))),
        "init_ta_deg": float(init_geom.get("ta_deg", float("nan"))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--out", type=Path, default=None)
    opts = ap.parse_args()

    out = opts.out or (ROOT / "scripts" / "results" / "p2_adv" / "probe_stage_a_rotation.json")
    ckpt = opts.run_dir / opts.ckpt
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    torch.set_num_threads(1)
    args = build_args(opts.scenario, 1)
    env = SingleCombatAdvEnv(opts.scenario)
    policy = PPOPolicy(args, env.observation_space, env.action_space, device=torch.device("cpu"))
    raw = torch.load(ckpt, map_location="cpu")
    policy.actor.load_state_dict(raw["actor"] if isinstance(raw, dict) and "actor" in raw else raw)
    policy.prep_rollout()
    ckpt_step = int(raw.get("steps", -1)) if isinstance(raw, dict) else -1

    episodes = []
    try:
        for rot in ROTATIONS:
            for seed in SEEDS:
                ep = run_episode(env, policy, args, seed, rot)
                episodes.append(ep)
                print("[rot=%5.1f seed=%d] reward=%+7.2f steps=%4d crash=%-10s tail=%.3f ds=%+7.1f "
                      "adv(100/200/395)=%d/%d/%d | g0 d/AO/TA=%.0f/%.1f/%.1f"
                      % (rot, seed, ep["reward"], ep["episode_steps"], ep["crash_reason"],
                         ep["tail_tracking_ratio"], ep["delta_s_geom"],
                         ep["adv_win_100"], ep["adv_win_200"], ep["adv_win_395.84"],
                         ep["init_distance_m"], ep["init_ao_deg"], ep["init_ta_deg"]), flush=True)
    finally:
        env.close()

    by_rot = {}
    for rot in ROTATIONS:
        eps = [e for e in episodes if e["rot_deg"] == rot]
        rew = [e["reward"] for e in eps]
        by_rot["%.1f" % rot] = {
            "n_episodes": len(eps),
            "mean_reward": float(np.mean(rew)),
            "std_reward": float(np.std(rew)),
            "min_reward": float(np.min(rew)),
            "max_reward": float(np.max(rew)),
            "mean_tail_tracking_ratio": float(np.mean([e["tail_tracking_ratio"] for e in eps])),
            "mean_delta_s_geom": float(np.mean([e["delta_s_geom"] for e in eps])),
            "ego_crash_rate": float(np.mean([e["ego_crashed"] for e in eps])),
            "adv_win_rate_eps100": float(np.mean([e["adv_win_100"] for e in eps])),
            "adv_win_rate_eps200": float(np.mean([e["adv_win_200"] for e in eps])),
            "adv_win_rate_eps395.84": float(np.mean([e["adv_win_395.84"] for e in eps])),
        }
    rot_means = [by_rot["%.1f" % r]["mean_reward"] for r in ROTATIONS]
    fluctuation = float(max(rot_means) - min(rot_means))
    init_spread = {
        "max_ao_spread_deg": float(max(
            max(e["init_ao_deg"] for e in episodes if e["seed"] == s) -
            min(e["init_ao_deg"] for e in episodes if e["seed"] == s) for s in SEEDS)),
        "max_ta_spread_deg": float(max(
            max(e["init_ta_deg"] for e in episodes if e["seed"] == s) -
            min(e["init_ta_deg"] for e in episodes if e["seed"] == s) for s in SEEDS)),
        "max_dist_spread_m": float(max(
            max(e["init_distance_m"] for e in episodes if e["seed"] == s) -
            min(e["init_distance_m"] for e in episodes if e["seed"] == s) for s in SEEDS)),
    }
    seeds_spread = {}
    for s in SEEDS:
        rw = [e["reward"] for e in episodes if e["seed"] == s]
        seeds_spread[str(s)] = {"mean": float(np.mean(rw)), "range": float(np.max(rw) - np.min(rw))}

    result = {
        "meta": {
            "probe": "stage_a_pure_azimuth_rotation_invariance",
            "run_dir": str(opts.run_dir), "ckpt": str(ckpt), "checkpoint_step": ckpt_step,
            "scenario": opts.scenario, "stage": "A", "swap": False,
            "rotations_deg": ROTATIONS, "seeds": SEEDS,
            "episodes_total": len(episodes), "episodes_per_rotation": len(SEEDS),
            "note": "same seed => identical Stage A relative geometry, rotated as a rigid pair",
        },
        "per_rotation": by_rot,
        "summary": {
            "mean_reward_by_rotation": rot_means,
            "rotation_mean_min": float(min(rot_means)),
            "rotation_mean_max": float(max(rot_means)),
            "rotation_mean_fluctuation": fluctuation,
            "rotation_mean_std": float(np.std(rot_means)),
            "fluctuation_lt_8": bool(fluctuation < 8.0),
            "mean_overall_reward": float(np.mean([e["reward"] for e in episodes])),
            "mean_overall_std_across_rotations": float(np.std(rot_means)),
            "max_within_seed_range": float(max(v["range"] for v in seeds_spread.values())),
            "seeds_spread": seeds_spread,
            "init_geometry_spread_across_rotations": init_spread,
            "gate_reference": {"stage_a_direction_reward_diff": 24.93033479140495,
                               "metric_note": "directional swap diff in gate_1500k_report (v2.8 best.pt@1384k)"},
        },
        "episodes": episodes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== STAGE A AZIMUTH ROTATION PROBE ===")
    for r in ROTATIONS:
        b = by_rot["%.1f" % r]
        print("rot=%5.1f mean_reward=%+7.2f std=%5.2f mean_ds=%+7.1f tail=%.4f"
              % (r, b["mean_reward"], b["std_reward"], b["mean_delta_s_geom"], b["mean_tail_tracking_ratio"]))
    print("rotation-mean fluctuation=%.3f (threshold <8.0 -> %s) | std=%.3f | max within-seed range=%.2f"
          % (fluctuation, fluctuation < 8.0, float(np.std(rot_means)),
             result["summary"]["max_within_seed_range"]))
    print("init geometry spread across rotations:", json.dumps(init_spread))
    print("saved ->", out)


if __name__ == "__main__":
    main()
