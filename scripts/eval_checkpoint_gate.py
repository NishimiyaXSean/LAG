"""Evaluate a saved checkpoint on the full 192-episode frozen gate and export ACMI traces.

Read-only with respect to training: builds the same vec-env / runner stack as
`train_p2_adv.py`, loads the requested checkpoint into the policy, then reuses
`AdvCombatRunner.evaluate_gate` (128 Stage B/C + 64 Stage A episodes).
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
from config import get_config
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv
from envs.JSBSim.utils.utils import parse_config
from scripts.train_p2_adv import AdvVecEnv, AdvCombatRunner


def build_args(scenario: str, seed: int = 1):
    cfg = parse_config(scenario)
    args = get_config().parse_args([])
    vars(args).update(cfg.training)
    args.scenario_name = scenario
    args.experiment_name = "eval-gate"
    args.seed = seed
    args.use_eval = True
    args.eval_at_start = False
    args.max_steps = int(cfg.max_steps)
    args.num_env_steps = 0
    return args


def export_acmi(scenario: str, ckpt: Path, out_dir: Path, seed: int = 1, stage: str = "C"):
    """Render one default/swapped pair of Stage C episodes to Tacview .acmi files."""
    env = SingleCombatAdvEnv(scenario)
    args = build_args(scenario, seed)
    policy = PPOPolicy(args, env.observation_space, env.action_space, device=torch.device("cpu"))
    raw = torch.load(ckpt, map_location="cpu")
    state = raw["actor"] if isinstance(raw, dict) and "actor" in raw else raw
    policy.actor.load_state_dict(state)
    policy.prep_rollout()

    out_dir.mkdir(parents=True, exist_ok=True)
    rot = float(np.random.default_rng(seed).uniform(0.0, 360.0))
    for direction, swap in (("default", False), ("swapped", True)):
        env.set_eval_init(seed=seed, swap=swap, stage=stage, rot_deg=rot)
        env._create_records = False
        obs = env.reset()
        rnn = np.zeros((env.num_agents, args.recurrent_hidden_layers, args.recurrent_hidden_size), dtype=np.float32)
        masks = np.ones((env.num_agents, 1), dtype=np.float32)
        path = out_dir / f"stageC_{direction}.acmi"
        env.render(mode="txt", filepath=str(path))
        steps = 0
        while True:
            with torch.no_grad():
                actions, rnn = policy.act(obs, rnn, masks, deterministic=True)
            obs, rewards, dones, info = env.step(actions.detach().cpu().numpy())
            env.render(mode="txt", filepath=str(path))
            steps += 1
            if np.all(dones):
                break
        print(f"[acmi] {direction:8s} steps={steps:4d} reason={info.get('crash_reason')} -> {path}")
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--scenario", default="1v1/NoWeapon/vsBaseline_p2_adv")
    parser.add_argument("--gate-mode", default="v28")
    parser.add_argument("--pair-scale", type=int, default=1)
    parser.add_argument("--report-name", default=None)
    parser.add_argument("--acmi", action="store_true")
    parser.add_argument("--acmi-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-throttle", type=float, default=None,
                        help="override pursuer throttle cap (0.72 Mil-Pursue default from yaml, 0.90 legacy AB)")
    parser.add_argument("--eval-threads", type=int, default=None,
                        help="override n_eval_rollout_threads for standalone batch evaluation")
    parser.add_argument("--compat-actor", action="store_true",
                        help="pad a legacy 15-dim actor to the 17-dim obs space (Day-1 baseline checkpoints)")
    opts = parser.parse_args()

    run_dir = opts.run_dir.resolve()
    ckpt = run_dir / opts.ckpt
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    torch.set_num_threads(1)
    args = build_args(opts.scenario, opts.seed)
    if opts.eval_threads is not None:
        args.n_eval_rollout_threads = int(opts.eval_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def make_env(rank):
        def _init():
            env = SingleCombatAdvEnv(opts.scenario)
            if opts.max_throttle is not None:
                env.set_opponent("pursue", max_throttle=float(opts.max_throttle))
            env.seed(args.seed + 1000 * rank)
            return env
        return _init

    envs = AdvVecEnv([make_env(i) for i in range(args.n_rollout_threads)])
    eval_envs = AdvVecEnv([make_env(100 + i) for i in range(args.n_eval_rollout_threads)])
    try:
        runner = AdvCombatRunner({
            "all_args": args,
            "envs": envs,
            "eval_envs": eval_envs,
            "device": torch.device("cpu"),
            "run_dir": run_dir,
            "render_mode": "txt",
        })
        if opts.compat_actor:
            from scripts.probe_day5_compat import load_compatible_actor
            padded = load_compatible_actor(runner.policy, ckpt)
            runner.policy.prep_rollout()
            print("compat-actor padding:", padded, flush=True)
            step = -1
        else:
            step = runner.load_checkpoint_into_policy(ckpt)
        report = runner.evaluate_gate(
            step if step >= 0 else 0,
            gate_mode=opts.gate_mode,
            report_name=opts.report_name or f"gate_{ckpt.stem}_report.json",
            extra={"evaluated_checkpoint": opts.ckpt, "evaluated_best_step": step},
            pair_scale=opts.pair_scale,
        )
        print(json.dumps(report, indent=2), flush=True)
    finally:
        envs.close()
        eval_envs.close()

    if opts.acmi:
        out_dir = opts.acmi_dir or (run_dir / f"acmi_{ckpt.stem}")
        export_acmi(opts.scenario, ckpt, out_dir, seed=opts.seed)


if __name__ == "__main__":
    main()
