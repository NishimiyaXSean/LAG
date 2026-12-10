"""Step 0 Go/No-Go Runway Compatibility Probe (Probe 1) using Day 1 336k checkpoint."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.ppo.ppo_policy import PPOPolicy
from config import get_config
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv


def load_compatible_actor(policy: PPOPolicy, ckpt_path: Path):
    raw = torch.load(ckpt_path, map_location="cpu")
    actor_sd = raw["actor"] if isinstance(raw, dict) and "actor" in raw else raw
    model_sd = policy.actor.state_dict()
    adapted = {}
    padded_layers = []

    for k, v in actor_sd.items():
        if k in model_sd and v.shape != model_sd[k].shape:
            if v.ndim == 2 and model_sd[k].ndim == 2 and v.shape[0] == model_sd[k].shape[0] and v.shape[1] < model_sd[k].shape[1]:
                new_w = torch.zeros_like(model_sd[k])
                new_w[:, : v.shape[1]] = v
                adapted[k] = new_w
                padded_layers.append(f"{k}: {tuple(v.shape)} -> {tuple(new_w.shape)}")
            else:
                raise RuntimeError(f"Incompatible layer shape for {k}: {v.shape} vs {model_sd[k].shape}")
        else:
            adapted[k] = v

    policy.actor.load_state_dict(adapted, strict=True)
    return padded_layers


def find_default_336k() -> Path:
    patterns = (
        "scripts/results/day1-eval-*/formal/checkpoints/step_0336000/actor_step_336000.pt",
        "scripts/results/day1-eval-*/formal/checkpoints/step_0336000/actor_latest.pt",
        "scripts/results/day1-eval-*/formal/actor_latest.pt",
    )
    for pattern in patterns:
        candidates = sorted(ROOT.glob(pattern))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(
        "Could not find the Day 1 336k actor under scripts/results/day1-eval-*/"
    )


def run_probe(ckpt_path: Path, use_energy_obs: bool, pairs: int = 16, base_seed: int = 1):
    env = SingleCombatAdvEnv("1v1/NoWeapon/vsBaseline_p2_adv")
    env.config.use_energy_obs = use_energy_obs
    env.load_task()

    args = get_config().parse_args([])
    policy = PPOPolicy(args, env.observation_space, env.action_space, device=torch.device("cpu"))
    padded = load_compatible_actor(policy, ckpt_path)
    policy.prep_rollout()

    records = []
    rng = np.random.default_rng(base_seed)
    for pair_idx in range(pairs):
        seed = base_seed + pair_idx
        rot_deg = float(rng.uniform(0.0, 360.0))
        for direction, swap in [("default", False), ("swapped", True)]:
            env.set_eval_init(seed=seed, swap=swap, stage="C", rot_deg=rot_deg)
            obs = env.reset()
            rnn_states = np.zeros((env.num_agents, args.recurrent_hidden_layers, args.recurrent_hidden_size), dtype=np.float32)
            masks = np.ones((env.num_agents, 1), dtype=np.float32)
            ep_reward = 0.0
            last_info = {}
            while True:
                with torch.no_grad():
                    actions, rnn_states = policy.act(obs, rnn_states, masks, deterministic=True)
                actions_np = actions.detach().cpu().numpy()
                obs, rewards, dones, info = env.step(actions_np)
                ep_reward += float(rewards[0, 0])
                last_info = info
                if bool(np.all(dones)):
                    break
            records.append({
                "pair": pair_idx,
                "seed": seed,
                "direction": direction,
                "rot_deg": rot_deg,
                "episode_steps": int(last_info.get("episode_steps", 0)),
                "ego_crashed": bool(last_info.get("ego_crashed", False)),
                "crash_reason": str(last_info.get("crash_reason", "none")),
                "min_airspeed_mps": float(last_info.get("min_airspeed_mps", float("nan"))),
                "reward": ep_reward,
            })

    env.close()
    crash_rate = float(np.mean([r["ego_crashed"] for r in records]))
    low_alt_rate = float(np.mean([r["crash_reason"] == "LowAltitude" for r in records]))
    min_cas_mean = float(np.mean([r["min_airspeed_mps"] for r in records]))
    min_cas_worst = float(np.min([r["min_airspeed_mps"] for r in records]))
    mean_steps = float(np.mean([r["episode_steps"] for r in records]))

    passed = (low_alt_rate <= 0.05) and (min_cas_mean >= 110.0)
    return {
        "checkpoint": str(ckpt_path),
        "obs_dim": int(env.observation_space.shape[0]),
        "padded_layers": padded,
        "episodes": len(records),
        "crash_rate": crash_rate,
        "low_altitude_crash_rate": low_alt_rate,
        "mean_min_airspeed_mps": min_cas_mean,
        "worst_min_airspeed_mps": min_cas_worst,
        "mean_episode_steps": mean_steps,
        "GO_NO_GO": "PASS" if passed else "FAIL",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "scripts/results/p2_adv/probe1_compat.json")
    opts = parser.parse_args()

    ckpt = opts.checkpoint or find_default_336k()
    res_15 = run_probe(ckpt, use_energy_obs=False, pairs=opts.pairs)
    res_17 = run_probe(ckpt, use_energy_obs=True, pairs=opts.pairs)

    report = {"probe1_15d_native": res_15, "probe1_17d_zero_padded": res_17}
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if res_15["GO_NO_GO"] != "PASS" or res_17["GO_NO_GO"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()