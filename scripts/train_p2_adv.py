"""Train and gate-evaluate 1v1 NoWeapon v2.1 policy with symmetric curriculum."""
import argparse
import csv
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_config
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv
from envs.JSBSim.utils.utils import parse_config
from envs.env_wrappers import SubprocVecEnv
from runner.jsbsim_runner import JSBSimRunner, _normalize_env_info, _t2n


class AdvVecEnv(SubprocVecEnv):
    """SubprocVecEnv extension supporting deterministic paired reset & curriculum progress."""

    def set_training_progress(self, progress: float):
        for idx in range(self.num_envs):
            self.env_method("set_training_progress", float(progress), indices=[idx])

    def reset_with_config(self, seeds: List[int], swaps: List[bool], stages: List[str] = None, rot_degs: List[float] = None):
        stages = stages or ["C"] * self.num_envs
        rot_degs = rot_degs or [0.0] * self.num_envs
        for idx in range(self.num_envs):
            self.env_method(
                "set_eval_init",
                int(seeds[idx]),
                bool(swaps[idx]),
                str(stages[idx]),
                float(rot_degs[idx]),
                indices=[idx],
            )
        obs = self.reset()
        for idx in range(self.num_envs):
            self.env_method("clear_eval_init", indices=[idx])
        return obs


class AdvCombatRunner(JSBSimRunner):
    def load(self):
        super().load()
        self.updates = 0
        self.rolled_back = 0
        self.history: List[float] = []
        self.best = -float("inf")
        self.best_crash_rate = None
        self.best_path = self.run_dir / "best.pt"
        self.last_eval_step = None
        self.rollback_peak = None

    def set_rates(self, index: int) -> float:
        args = self.all_args
        total_updates = max(1, self.num_env_steps // (self.buffer_size * self.n_rollout_threads))
        fraction = min(index / max(1, total_updates - 1), 1.0)
        # Rollback penalty is multiplicative; without a floor eight rollbacks drive
        # the learning rate to ~5e-7 and freeze the optimiser for the rest of the run.
        # Floor raised to 0.75 so the second half keeps enough lr to refine high-g turns.
        lr_scale = max(0.75, 0.5 ** self.rolled_back)
        lr = (args.lr + fraction * (args.final_lr - args.lr)) * lr_scale
        actor, critic = self.policy.optimizer.param_groups
        actor["lr"] = lr
        critic["lr"] = 2.0 * lr
        return lr

    def should_rollback(self, score: float, steps: int, crash_rate: float = None) -> bool:
        """Rollback requires a drawdown AND a crash spike (strict AND).

        v2.1/v2.2 lesson: an absolute floor (`best > rollback_min_score`) silently
        disabled the guard once the reward scale drifted below it. Drawdown is now
        measured only against the running peak.

        v2.3 lesson: a pure drawdown test missed the "low-crash dogfight -> high-crash
        dive" relapse (296k crash 0.203 -> 328k 0.875 while the score moved 1.69).

        v2.6 lesson: combining those two clauses with OR created a limit cycle. The
        best point had crash 0.0, so every later eval with crash > 0.35 counted as a
        spike and reset the policy every cooldown window (41 rollbacks) — the run was
        pinned to its 424k weights and entropy never contracted (-0.8%). Both
        conditions must now hold together, so a still-competitive score is not
        interrupted by crash noise, and a crash spike on a healthy score is tolerated.
        """
        args = self.all_args
        if steps < int(getattr(args, "rollback_cooldown_steps", 160000)):
            return False
        if self.rolled_back >= int(getattr(args, "rollback_limit", 2)):
            return False
        drawdown = score < (self.best - float(getattr(args, "rollback_margin", 15.0)))
        if not drawdown:
            return False
        if crash_rate is None or self.best_crash_rate is None:
            return False
        crash_margin = float(getattr(args, "rollback_crash_margin", 0.35))
        return float(crash_rate) > float(self.best_crash_rate) + crash_margin

    def snapshot(self, path: Path, steps: int):
        state = {
            "steps": steps,
            "actor": self.policy.actor.state_dict(),
            "critic": self.policy.critic.state_dict(),
            "optimizer": self.policy.optimizer.state_dict(),
            "rollbacks": self.rolled_back,
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def _append_csv(self, name: str, row: dict):
        path = self.run_dir / name
        write_header = (not path.exists()) or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)

    def train(self):
        total_updates = max(1, self.num_env_steps // (self.buffer_size * self.n_rollout_threads))
        self.envs.set_training_progress(self.updates / float(total_updates))

        lr = self.set_rates(self.updates)
        coef = self.trainer.entropy_coef
        info = super().train()
        if not np.isfinite(list(info.values())).all():
            raise ValueError(f"Nonfinite PPO update at update {self.updates}: {info}")

        entropy = -float(info["policy_entropy_loss"])
        # Threshold is expressed in the per-sample scale used by the standard
        # batch-mean entropy (uniform reference ~0.0145 for 41x41x41x30). The old
        # 0.2 constant came from the per_sample_entropy=True scale and would now
        # fire on every update, ramping entropy_coef to the 0.05 cap.
        if entropy < float(getattr(self.all_args, "entropy_floor", 0.002)):
            self.trainer.entropy_coef = min(0.05, coef * 1.5)

        self.updates += 1
        steps = self.updates * self.buffer_size * self.n_rollout_threads
        self._append_csv(
            "updates.csv",
            {
                "steps": steps,
                "actor_lr": lr,
                "critic_lr": 2.0 * lr,
                "entropy_coef": coef,
                "entropy": entropy,
                **info,
            },
        )
        return info

    @torch.no_grad()
    def run_paired_suite(self, total_num_steps: int, stage_pairs: Dict[str, int], base_seed: int = 100) -> List[dict]:
        """Run deterministic paired episodes across requested geometry stages (A/B/C)."""
        tasks = []
        rng = np.random.default_rng(base_seed)
        pair_counter = 0
        for stage, n_pairs in stage_pairs.items():
            for _ in range(n_pairs):
                seed = base_seed + pair_counter
                rot_deg = float(rng.uniform(0.0, 360.0))
                tasks.append({"pair_idx": pair_counter, "seed": seed, "stage": stage, "direction": "default", "swap": False, "rot_deg": rot_deg})
                tasks.append({"pair_idx": pair_counter, "seed": seed, "stage": stage, "direction": "swapped", "swap": True, "rot_deg": rot_deg})
                pair_counter += 1

        n_threads = self.n_eval_rollout_threads
        records = []
        for start in range(0, len(tasks), n_threads):
            batch = tasks[start : start + n_threads]
            active = [i < len(batch) for i in range(n_threads)]
            seeds = [batch[i]["seed"] if i < len(batch) else batch[-1]["seed"] for i in range(n_threads)]
            swaps = [batch[i]["swap"] if i < len(batch) else batch[-1]["swap"] for i in range(n_threads)]
            stages = [batch[i]["stage"] if i < len(batch) else batch[-1]["stage"] for i in range(n_threads)]
            rots = [batch[i]["rot_deg"] if i < len(batch) else batch[-1]["rot_deg"] for i in range(n_threads)]

            eval_obs = self.eval_envs.reset_with_config(seeds=seeds, swaps=swaps, stages=stages, rot_degs=rots)
            eval_masks = np.ones((n_threads, *self.buffer.masks.shape[2:]), dtype=np.float32)
            eval_rnn = np.zeros((n_threads, *self.buffer.rnn_states_actor.shape[2:]), dtype=np.float32)
            ep_rewards = np.zeros((n_threads,), dtype=np.float64)

            while any(active):
                self.policy.prep_rollout()
                actions, eval_rnn = self.policy.act(
                    np.concatenate(eval_obs),
                    np.concatenate(eval_rnn),
                    np.concatenate(eval_masks),
                    deterministic=True,
                )
                actions = np.array(np.split(_t2n(actions), n_threads))
                eval_rnn = np.array(np.split(_t2n(eval_rnn), n_threads))
                eval_obs, rewards, dones, infos = self.eval_envs.step(actions)
                dones_env = np.all(dones.squeeze(axis=-1), axis=-1)

                for idx in range(n_threads):
                    if not active[idx]:
                        continue
                    ep_rewards[idx] += float(rewards[idx, 0, 0])
                    if bool(dones_env[idx]):
                        inf = _normalize_env_info(infos[idx])
                        records.append({
                            "steps": total_num_steps,
                            "pair_idx": batch[idx]["pair_idx"],
                            "seed": batch[idx]["seed"],
                            "stage": batch[idx]["stage"],
                            "direction": batch[idx]["direction"],
                            "episode_steps": int(inf.get("episode_steps", 0)),
                            "reward": float(ep_rewards[idx]),
                            "ego_crashed": int(bool(inf.get("ego_crashed", False))),
                            "crash_reason": str(inf.get("crash_reason", "none")),
                            "min_airspeed_mps": float(inf.get("min_airspeed_mps", float("nan"))),
                            "tail_tracking_ratio": float(inf.get("tail_tracking_ratio", 0.0)),
                            "delta_s_geom": float(inf.get("delta_s_geom", 0.0)),
                            "advantage_win": int(inf.get("advantage_win", 0)),
                            "advantage_draw": int(inf.get("advantage_draw", 0)),
                        })
                        active[idx] = False

                eval_masks = np.ones_like(eval_masks, dtype=np.float32)
                eval_masks[dones_env] = 0.0
                eval_rnn[dones_env] = 0.0

        return records

    @torch.no_grad()
    def eval(self, total_num_steps: int):
        records = self.run_paired_suite(
            total_num_steps=total_num_steps,
            stage_pairs={
                "B": int(getattr(self.all_args, "eval_pairs", 16)),
                "C": int(getattr(self.all_args, "eval_pairs", 16)),
            },
            base_seed=int(getattr(self.all_args, "seed", 1)) + 1000,
        )
        default_r = [r for r in records if r["direction"] == "default"]
        swapped_r = [r for r in records if r["direction"] == "swapped"]

        paired_reward = 0.5 * (np.mean([r["reward"] for r in default_r]) + np.mean([r["reward"] for r in swapped_r]))
        paired_win = 0.5 * (np.mean([r["advantage_win"] for r in default_r]) + np.mean([r["advantage_win"] for r in swapped_r]))
        paired_tail = 0.5 * (np.mean([r["tail_tracking_ratio"] for r in default_r]) + np.mean([r["tail_tracking_ratio"] for r in swapped_r]))
        paired_crash = 0.5 * (np.mean([r["ego_crashed"] for r in default_r]) + np.mean([r["ego_crashed"] for r in swapped_r]))
        paired_cas = 0.5 * (np.mean([r["min_airspeed_mps"] for r in default_r]) + np.mean([r["min_airspeed_mps"] for r in swapped_r]))
        reward_diff = abs(float(np.mean([r["reward"] for r in default_r]) - np.mean([r["reward"] for r in swapped_r])))

        self.history.append(float(paired_reward))
        if paired_reward > self.best:
            self.best = float(paired_reward)
            self.best_crash_rate = float(paired_crash)
            self.snapshot(self.best_path, total_num_steps)
        elif self.should_rollback(float(paired_reward), total_num_steps, float(paired_crash)):
            self.rollback_peak = self.best
            saved = torch.load(self.best_path, map_location="cpu")
            self.policy.actor.load_state_dict(saved["actor"])
            self.policy.critic.load_state_dict(saved["critic"])
            self.policy.optimizer.load_state_dict(saved["optimizer"])
            self.rolled_back += 1
            self.set_rates(max(0, self.updates - 1))
            self.buffer.rnn_states_actor[0].fill(0)
            self.buffer.rnn_states_critic[0].fill(0)

        self._append_csv(
            "paired_eval.csv",
            {
                "steps": total_num_steps,
                "paired_reward": float(paired_reward),
                "reward_diff": reward_diff,
                "advantage_win_rate": float(paired_win),
                "tail_tracking_ratio": float(paired_tail),
                "crash_rate": float(paired_crash),
                "min_airspeed_mps": float(paired_cas),
                "rollbacks": self.rolled_back,
            },
        )
        self.last_eval_step = total_num_steps
        logging.info(
            "Rolling Eval @ %d | reward=%.2f (diff=%.2f) adv_win=%.3f tail=%.3f crash=%.3f min_cas=%.1f m/s",
            total_num_steps,
            paired_reward,
            reward_diff,
            paired_win,
            paired_tail,
            paired_crash,
            paired_cas,
        )

    def run(self):
        super().run()
        if self.use_eval and self.last_eval_step != self.total_num_steps:
            self.eval(self.total_num_steps)
            self.save_checkpoint(self.total_num_steps)

    def load_checkpoint_into_policy(self, path: Path) -> int:
        """Load an actor/critic snapshot and return its recorded training step."""
        raw = torch.load(path, map_location="cpu")
        if isinstance(raw, dict) and "actor" in raw:
            self.policy.actor.load_state_dict(raw["actor"])
            if "critic" in raw:
                self.policy.critic.load_state_dict(raw["critic"])
            step = int(raw.get("steps", -1))
        else:
            self.policy.actor.load_state_dict(raw)
            step = -1
        self.policy.prep_rollout()
        return step

    def load_best_for_gate(self):
        """Prefer the best checkpoint; fall back to actor_latest.pt."""
        best = self.run_dir / "best.pt"
        if best.exists():
            step = self.load_checkpoint_into_policy(best)
            logging.info("Gate target: best.pt (step=%s)", step)
            return "best.pt", step
        latest = self.run_dir / "actor_latest.pt"
        if latest.exists():
            step = self.load_checkpoint_into_policy(latest)
            logging.info("Gate target: actor_latest.pt (no best.pt found)")
            return "actor_latest.pt", step
        logging.warning("Gate target: in-memory policy (no checkpoint on disk)")
        return "in_memory", -1

    def evaluate_gate(self, total_num_steps: int, gate_mode: str = "200k",
                      report_name: str = None, extra: dict = None) -> dict:
        """Execute full 192-episode gate suite: 128 B/C episodes (32 B + 32 C pairs) + 64 Stage A episodes (32 A pairs)."""
        records = self.run_paired_suite(
            total_num_steps=total_num_steps,
            stage_pairs={"B": 32, "C": 32, "A": 32},
            base_seed=50000,
        )
        bc = [r for r in records if r["stage"] in ("B", "C")]
        stage_a = [r for r in records if r["stage"] == "A"]

        bc_def = [r for r in bc if r["direction"] == "default"]
        bc_swp = [r for r in bc if r["direction"] == "swapped"]

        low_alt_bc = float(np.mean([r["crash_reason"] == "LowAltitude" for r in bc]))
        mean_dur_bc_s = float(np.mean([r["episode_steps"] * 0.2 for r in bc]))
        tail_bc = float(np.mean([r["tail_tracking_ratio"] for r in bc]))
        adv_win_bc = float(np.mean([r["advantage_win"] for r in bc]))
        envelope_violations = int(sum(1 for r in records if r["min_airspeed_mps"] < 110.0))
        deep_stalls = int(sum(1 for r in records if r["min_airspeed_mps"] < 100.0))
        stall_episodes = envelope_violations
        dir_diff = abs(float(np.mean([r["reward"] for r in bc_def]) - np.mean([r["reward"] for r in bc_swp])))
        max_drawdown = 0.0
        for i in range(1, len(self.history)):
            max_drawdown = max(max_drawdown, self.history[i - 1] - self.history[i])

        if gate_mode == "500k":
            checks = {
                "tail_tracking_ratio_ge_0.15": tail_bc >= 0.15,
                "advantage_win_rate_ge_0.20": adv_win_bc >= 0.20,
                "low_alt_crash_bc_le_0.05": low_alt_bc <= 0.05,
                "stall_episodes_eq_0": stall_episodes == 0,
                "direction_reward_diff_le_8.0": dir_diff <= 8.0,
                "max_eval_drawdown_le_60.0": max_drawdown <= 60.0,
            }
        else:
            checks = {
                "low_alt_crash_bc_le_0.15": low_alt_bc <= 0.15,
                "mean_duration_bc_ge_150s": mean_dur_bc_s >= 150.0,
                "tail_tracking_ratio_ge_0.08": tail_bc >= 0.08,
                "advantage_win_rate_ge_0.10": adv_win_bc >= 0.10,
                "stall_episodes_eq_0": stall_episodes == 0,
                "direction_reward_diff_le_8.0": dir_diff <= 8.0,
                "max_eval_drawdown_le_60.0": max_drawdown <= 60.0,
            }

        report = {
            "gate_mode": gate_mode,
            "total_num_steps": total_num_steps,
            "bc_episodes": len(bc),
            "stage_a_episodes": len(stage_a),
            "metrics_bc": {
                "low_altitude_crash_rate": low_alt_bc,
                "mean_duration_s": mean_dur_bc_s,
                "tail_tracking_ratio": tail_bc,
                "advantage_win_rate": adv_win_bc,
                "direction_reward_diff": dir_diff,
                "max_adjacent_drawdown": max_drawdown,
                "stall_episodes": stall_episodes,
                "envelope_violation_lt_110mps": envelope_violations,
                "deep_stall_lt_100mps": deep_stalls,
            },
            "metrics_stage_a": {
                "low_altitude_crash_rate": float(np.mean([r["crash_reason"] == "LowAltitude" for r in stage_a])),
                "tail_tracking_ratio": float(np.mean([r["tail_tracking_ratio"] for r in stage_a])),
                "advantage_win_rate": float(np.mean([r["advantage_win"] for r in stage_a])),
                "mean_reward": float(np.mean([r["reward"] for r in stage_a])),
            },
            "checks": checks,
            "GATE_PASSED": all(checks.values()),
        }
        if extra:
            report.update(extra)
        name = report_name or f"gate_{gate_mode}_report.json"
        (self.run_dir / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="1v1/NoWeapon/vsBaseline_p2_adv")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--smoke", action="store_true", help="Run 16,000-step smoke verification")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=ROOT / "scripts/results/p2_adv")
    opts = parser.parse_args()

    cfg = parse_config(opts.scenario)
    args = get_config().parse_args([])
    vars(args).update(cfg.training)
    args.scenario_name = opts.scenario
    args.experiment_name = "p2-adv-smoke" if opts.smoke else f"p2-adv-{opts.steps}"
    args.seed = opts.seed
    args.use_eval = True
    args.eval_at_start = False
    args.max_steps = int(cfg.max_steps)
    args.num_env_steps = 16000 if opts.smoke else int(opts.steps)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    opts.output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.experiment_name}-", dir=opts.output_root))
    print(f"Run directory: {run_dir}", flush=True)

    def make_env(rank: int):
        def _init():
            env = SingleCombatAdvEnv(opts.scenario)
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
        runner.run()
        if not opts.smoke:
            gate_mode = "500k" if args.num_env_steps >= 500000 else "200k"
            ckpt_name, ckpt_step = runner.load_best_for_gate()
            gate_report = runner.evaluate_gate(
                args.num_env_steps,
                gate_mode=gate_mode,
                report_name=f"gate_{int(args.num_env_steps // 1000)}k_report.json",
                extra={"evaluated_checkpoint": ckpt_name, "evaluated_best_step": ckpt_step},
            )
            print(json.dumps(gate_report, indent=2), flush=True)
    finally:
        envs.close()
        eval_envs.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()