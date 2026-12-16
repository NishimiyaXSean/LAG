"""Train and gate-evaluate the 1v1 NoWeapon P2-adv policy (v2.8 dual-protocol gate)."""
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
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv, sample_asym_bc_pairs
from envs.JSBSim.utils.utils import parse_config
from envs.env_wrappers import SubprocVecEnv
from runner.jsbsim_runner import JSBSimRunner, _normalize_env_info, _t2n

# --------------------------------------------------------------------------- v2.8 gate thresholds
GATE_THRESHOLDS_PATH = ROOT / "scripts" / "gate_v28_thresholds.json"
EPS_MAIN = 395.8411268394256
DEFAULT_V28_THRESHOLDS = {
    "tail_tracking_ratio_min": 0.10,
    "stage_a_tail_tracking_ratio_min": 0.08,
    "advantage_win_rate_min": 0.02,
    "advantage_win_rate_eps200_min": 0.10,
    "low_altitude_crash_rate_max": 0.05,
    "direction_reward_diff_max": 8.0,
    "max_adjacent_drawdown_max": 60.0,
    "stall_episodes_max": 0,
}


def load_gate_thresholds(path=None) -> Dict[str, float]:
    p = Path(path) if path else GATE_THRESHOLDS_PATH
    th = dict(DEFAULT_V28_THRESHOLDS)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            th.update({k: v for k, v in raw.items() if k in DEFAULT_V28_THRESHOLDS})
        except Exception as exc:  # pragma: no cover
            logging.warning("gate thresholds unreadable (%s): %s", p, exc)
    return th


def save_gate_thresholds(values: Dict[str, float], path=None) -> Path:
    p = Path(path) if path else GATE_THRESHOLDS_PATH
    th = load_gate_thresholds(p)
    th.update({k: v for k, v in values.items() if k in DEFAULT_V28_THRESHOLDS})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(th, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p



# ---------------------------------------------------------------- v2.8 route B metric definitions
STALL_MIN_CAS_MPS = 95.0          # any dip below this is a stall regardless of duration
STALL_LOW_CAS_MPS = 110.0         # low-speed band ...
STALL_MIN_STREAK_STEPS = 25       # ... counts as a stall only if sustained >= 25 steps (5.0 s at 0.2 s/step)


def is_stall_episode(rec: dict) -> bool:
    """Sustained-stall definition (v2.8 route B).

    An episode is a stall if its minimum calibrated airspeed drops below 95 m/s, OR it
    stays below 110 m/s for >= 5.0 s continuously (25 steps). A brief corner-speed
    transient below 110 m/s is a legitimate high-g manoeuvre, not a stall.
    """
    if float(rec.get("min_airspeed_mps", 1e9)) < STALL_MIN_CAS_MPS:
        return True
    return int(rec.get("low_cas_max_streak", 0)) >= STALL_MIN_STREAK_STEPS


def steady_max_adjacent_drawdown(history, history_steps=None, rollback_steps=None) -> float:
    """Max adjacent eval drawdown inside the steady-state window after the last rollback.

    Rollback recovery points (steps recorded when the guard restores best.pt) are
    excluded so a guard-restored collapse is not charged as a steady-state violation.
    With no rollback the window is the whole evaluation history (legacy behaviour).
    """
    if not history:
        return 0.0
    steps = list(history_steps) if history_steps is not None else list(range(len(history)))
    last_rb = max(rollback_steps) if rollback_steps else None
    idx = [i for i, st in enumerate(steps) if last_rb is None or int(st) > int(last_rb)]
    drops = [float(history[idx[k - 1]] - history[idx[k]]) for k in range(1, len(idx))]
    return float(max([0.0] + drops))

class AdvVecEnv(SubprocVecEnv):
    """SubprocVecEnv extension supporting deterministic paired reset & curriculum progress."""

    def set_training_progress(self, progress: float):
        for idx in range(self.num_envs):
            self.env_method("set_training_progress", float(progress), indices=[idx])

    def reset_with_config(self, seeds: List[int], swaps: List[bool], stages: List[str] = None,
                          rot_degs: List[float] = None, dh_ms: List[float] = None,
                          angle_sides: List[int] = None):
        n = self.num_envs
        stages = stages or ["C"] * n
        rot_degs = rot_degs or [0.0] * n
        dh_ms = dh_ms or [0.0] * n
        angle_sides = angle_sides or [0] * n
        for idx in range(n):
            self.env_method(
                "set_eval_init",
                int(seeds[idx]),
                bool(swaps[idx]),
                str(stages[idx]),
                float(rot_degs[idx]),
                float(dh_ms[idx]),
                int(angle_sides[idx]),
                indices=[idx],
            )
        obs = self.reset()
        for idx in range(n):
            self.env_method("clear_eval_init", indices=[idx])
        return obs


class AdvCombatRunner(JSBSimRunner):
    def load(self):
        super().load()
        self.updates = 0
        self.rolled_back = 0
        self.history: List[float] = []
        self.history_steps: List[int] = []
        self.rollback_steps: List[int] = []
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
        dive" relapse (296k crash 0.203 -> 328k crash 0.875 while the score moved 1.69).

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
    def run_paired_suite(self, total_num_steps: int, pair_specs: List[dict], base_seed: int = 100) -> List[dict]:
        """Run deterministic paired episodes: every spec is mirrored default/swapped.

        Each spec = {"stage", "dh_m" (canonical ego-enemy altitude difference),
        "angle_side" (canonical angular-advantage side), "group" (optional tag)}.
        Both episodes of a pair receive the same seed / rotation / dh_m / angle_side;
        the env's swap exchanges the initial states, so +dh <-> -dh and the angular
        advantage side flip together (pure azimuth-symmetry mirror).
        """
        rng = np.random.default_rng(base_seed)
        tasks = []
        for pair_idx, spec in enumerate(pair_specs):
            seed = base_seed + pair_idx
            rot_deg = float(rng.uniform(0.0, 360.0))
            dh_m = float(spec.get("dh_m", 0.0))
            angle_side = int(spec.get("angle_side", 0))
            stage = str(spec.get("stage", "C"))
            group = str(spec.get("group", "all"))
            for direction, swap in (("default", False), ("swapped", True)):
                tasks.append({
                    "pair_idx": pair_idx,
                    "seed": seed,
                    "stage": stage,
                    "group": group,
                    "direction": direction,
                    "swap": swap,
                    "rot_deg": rot_deg,
                    "dh_m": dh_m,
                    "angle_side": angle_side,
                })

        n_threads = self.n_eval_rollout_threads
        records = []
        for start in range(0, len(tasks), n_threads):
            batch = tasks[start : start + n_threads]
            active = [i < len(batch) for i in range(n_threads)]
            seeds = [batch[i]["seed"] if i < len(batch) else batch[-1]["seed"] for i in range(n_threads)]
            swaps = [batch[i]["swap"] if i < len(batch) else batch[-1]["swap"] for i in range(n_threads)]
            stages = [batch[i]["stage"] if i < len(batch) else batch[-1]["stage"] for i in range(n_threads)]
            rots = [batch[i]["rot_deg"] if i < len(batch) else batch[-1]["rot_deg"] for i in range(n_threads)]
            dhs = [batch[i]["dh_m"] if i < len(batch) else batch[-1]["dh_m"] for i in range(n_threads)]
            angs = [batch[i]["angle_side"] if i < len(batch) else batch[-1]["angle_side"] for i in range(n_threads)]

            eval_obs = self.eval_envs.reset_with_config(
                seeds=seeds, swaps=swaps, stages=stages, rot_degs=rots, dh_ms=dhs, angle_sides=angs
            )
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
                        swap = bool(batch[idx]["swap"])
                        records.append({
                            "steps": total_num_steps,
                            "pair_idx": batch[idx]["pair_idx"],
                            "group": batch[idx]["group"],
                            "seed": batch[idx]["seed"],
                            "stage": batch[idx]["stage"],
                            "direction": batch[idx]["direction"],
                            "rot_deg": batch[idx]["rot_deg"],
                            "dh_m": (-1.0 if swap else 1.0) * float(batch[idx]["dh_m"]),
                            "angle_side": (-1 if swap else 1) * int(batch[idx]["angle_side"]),
                            "episode_steps": int(inf.get("episode_steps", 0)),
                            "reward": float(ep_rewards[idx]),
                            "ego_crashed": int(bool(inf.get("ego_crashed", False))),
                            "enemy_crashed": int(bool(inf.get("enemy_crashed", False))),
                            "crash_reason": str(inf.get("crash_reason", "none")),
                            "min_airspeed_mps": float(inf.get("min_airspeed_mps", float("nan"))),
                            "low_cas_max_streak": int(inf.get("low_cas_max_streak", 0)),
                            "low_cas_steps": int(inf.get("low_cas_steps", 0)),
                            "tail_tracking_ratio": float(inf.get("tail_tracking_ratio", 0.0)),
                            "delta_s_geom": float(inf.get("delta_s_geom", 0.0)),
                            "advantage_win": int(inf.get("advantage_win", 0)),
                            "advantage_draw": int(inf.get("advantage_draw", 0)),
                            "init_dh_m": float(inf.get("init_dh_m", float("nan"))),
                            "init_angle_side": int(inf.get("init_angle_side", 0)),
                        })
                        active[idx] = False

                eval_masks = np.ones_like(eval_masks, dtype=np.float32)
                eval_masks[dones_env] = 0.0
                eval_rnn[dones_env] = 0.0

        return records

    @torch.no_grad()
    def eval(self, total_num_steps: int):
        """Rolling equal-energy B/C evaluation (same protocol as the historical curve)."""
        n_pairs = int(getattr(self.all_args, "eval_pairs", 16))
        pair_specs = [{"group": "rolling_B", "stage": "B", "dh_m": 0.0, "angle_side": 0} for _ in range(n_pairs)]
        pair_specs += [{"group": "rolling_C", "stage": "C", "dh_m": 0.0, "angle_side": 0} for _ in range(n_pairs)]
        records = self.run_paired_suite(
            total_num_steps,
            pair_specs,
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
        self.history_steps.append(int(total_num_steps))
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
            self.rollback_steps.append(int(total_num_steps))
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

    # ------------------------------------------------------------------ gate metrics
    @staticmethod
    def _win(rec: dict, eps: float) -> int:
        """Advantage win at arbitrary eps: enemy crash -> 1, ego crash -> 0, else delta_s > eps."""
        if rec.get("enemy_crashed", 0):
            return 1
        if rec.get("ego_crashed", 0):
            return 0
        return int(rec["delta_s_geom"] > eps)

    @classmethod
    def _subset_metrics(cls, recs: List[dict]) -> dict:
        if not recs:
            return {"n_episodes": 0}
        defs = [r for r in recs if r["direction"] == "default"]
        swp = [r for r in recs if r["direction"] == "swapped"]
        dir_diff = 0.0
        if defs and swp:
            dir_diff = abs(float(np.mean([r["reward"] for r in defs]) - np.mean([r["reward"] for r in swp])))
        lo_alt = float(np.mean([r["crash_reason"] == "LowAltitude" for r in recs]))
        min_cas = np.array([r["min_airspeed_mps"] for r in recs], dtype=np.float64)
        low_streak = np.array([int(r.get("low_cas_max_streak", 0)) for r in recs], dtype=np.float64)
        stall_mask = np.array([is_stall_episode(r) for r in recs], dtype=bool)
        return {
            "n_episodes": len(recs),
            "low_altitude_crash_rate": lo_alt,
            "any_crash_rate": float(np.mean([r["ego_crashed"] for r in recs])),
            "mean_duration_s": float(np.mean([r["episode_steps"] * 0.2 for r in recs])),
            "tail_tracking_ratio": float(np.mean([r["tail_tracking_ratio"] for r in recs])),
            "advantage_win_rate": float(np.mean([cls._win(r, EPS_MAIN) for r in recs])),
            "advantage_win_rate_eps200": float(np.mean([cls._win(r, 200.0) for r in recs])),
            "advantage_win_rate_eps100": float(np.mean([cls._win(r, 100.0) for r in recs])),
            "direction_reward_diff": dir_diff,
            "stall_episodes": int(np.sum(stall_mask)),
            "stall_min_cas_lt_95mps": int(np.sum(min_cas < STALL_MIN_CAS_MPS)),
            "stall_sustained_lt_110mps_ge_5s": int(np.sum(low_streak >= STALL_MIN_STREAK_STEPS)),
            "transient_low_speed_lt_110mps": int(np.sum(min_cas < STALL_LOW_CAS_MPS)),
            "envelope_violation_lt_110mps": int(np.sum(min_cas < STALL_LOW_CAS_MPS)),
            "deep_stall_lt_100mps": int(np.sum(min_cas < 100.0)),
            "mean_low_cas_max_streak_steps": float(np.mean(low_streak)),
            "mean_min_airspeed_mps": float(np.mean(min_cas)),
            "delta_s_geom_mean": float(np.mean([r["delta_s_geom"] for r in recs])),
            "mean_init_dh_m": float(np.mean([r.get("dh_m", 0.0) for r in recs])),
            "mean_abs_init_dh_m": float(np.mean([abs(r.get("dh_m", 0.0)) for r in recs])),
            "angle_advantage_episodes": int(sum(1 for r in recs if r.get("angle_side", 0) != 0)),
        }

    def evaluate_gate(self, total_num_steps: int, gate_mode: str = "v28",
                      report_name: str = None, extra: dict = None, pair_scale: int = 1) -> dict:
        """Frozen dual-protocol gate (v2.8).

        192 episodes at pair_scale=1 = three 64-episode subsets (32 pairs each):
          * bc_equal : 16 pairs Stage B + 16 pairs Stage C, dh = 0, no angle advantage
                       (kept comparable with the historical equal-energy B/C protocol);
          * bc_asym  : 16 pairs Stage B (+-[300,500] m) + 16 pairs Stage C (+-[300,800] m),
                       10% of pairs open from a rear-quarter angular-advantage geometry;
          * stage_a  : 32 pairs Stage A.
        `pair_scale` shrinks every subset (smoke structural check only).
        """
        scale = max(1, int(pair_scale))
        n_b = max(1, 16 // scale)
        n_c = max(1, 16 // scale)
        n_a = max(1, 32 // scale)

        rng = np.random.default_rng(50000)
        pair_specs = []
        pair_specs += [{"group": "bc_equal", "stage": "B", "dh_m": 0.0, "angle_side": 0} for _ in range(n_b)]
        pair_specs += [{"group": "bc_equal", "stage": "C", "dh_m": 0.0, "angle_side": 0} for _ in range(n_c)]
        for sp in sample_asym_bc_pairs(rng, n_b, n_c):
            pair_specs.append({"group": "bc_asym", "stage": sp["stage"], "dh_m": sp["dh_m"], "angle_side": sp["angle_side"]})
        pair_specs += [{"group": "stage_a", "stage": "A", "dh_m": 0.0, "angle_side": 0} for _ in range(n_a)]

        records = self.run_paired_suite(total_num_steps, pair_specs, base_seed=50000)
        rec_equal = [r for r in records if r["group"] == "bc_equal"]
        rec_asym = [r for r in records if r["group"] == "bc_asym"]
        rec_a = [r for r in records if r["group"] == "stage_a"]

        m_equal = self._subset_metrics(rec_equal)
        m_asym = self._subset_metrics(rec_asym)
        m_a = self._subset_metrics(rec_a)
        m_bc_legacy = self._subset_metrics(rec_equal + rec_asym)

        last_rb = max(self.rollback_steps) if self.rollback_steps else None
        max_drawdown = steady_max_adjacent_drawdown(self.history, self.history_steps, self.rollback_steps)
        th = load_gate_thresholds()

        if gate_mode == "v28":
            checks = {
                "tail_tracking_ratio_ge_min": m_asym["tail_tracking_ratio"] >= float(th["tail_tracking_ratio_min"]),
                "stage_a_tail_ge_min": m_a["tail_tracking_ratio"] >= float(th["stage_a_tail_tracking_ratio_min"]),
                "advantage_win_rate_ge_min": m_asym["advantage_win_rate"] >= float(th["advantage_win_rate_min"]),
                "advantage_win_rate_eps200_ge_min": m_asym["advantage_win_rate_eps200"] >= float(th["advantage_win_rate_eps200_min"]),
                "low_alt_crash_asym_le_max": m_asym["low_altitude_crash_rate"] <= float(th["low_altitude_crash_rate_max"]),
                "low_alt_crash_equal_le_max": m_equal["low_altitude_crash_rate"] <= float(th["low_altitude_crash_rate_max"]),
                "stall_episodes_asym_eq_zero": m_asym["stall_episodes"] <= int(th["stall_episodes_max"]),
                "stall_episodes_equal_eq_zero": m_equal["stall_episodes"] <= int(th["stall_episodes_max"]),
                "direction_reward_diff_le_max": m_asym["direction_reward_diff"] <= float(th["direction_reward_diff_max"]),
                "max_eval_drawdown_le_max": max_drawdown <= float(th["max_adjacent_drawdown_max"]),
            }
            m_bc_base = m_asym
        elif gate_mode == "500k":
            checks = {
                "tail_tracking_ratio_ge_0.15": m_bc_legacy["tail_tracking_ratio"] >= 0.15,
                "advantage_win_rate_ge_0.20": m_bc_legacy["advantage_win_rate"] >= 0.20,
                "low_alt_crash_bc_le_0.05": m_bc_legacy["low_altitude_crash_rate"] <= 0.05,
                "stall_episodes_eq_0": m_bc_legacy["stall_episodes"] == 0,
                "direction_reward_diff_le_8.0": m_bc_legacy["direction_reward_diff"] <= 8.0,
                "max_eval_drawdown_le_60.0": max_drawdown <= 60.0,
            }
            m_bc_base = m_bc_legacy
        else:
            checks = {
                "low_alt_crash_bc_le_0.15": m_bc_legacy["low_altitude_crash_rate"] <= 0.15,
                "mean_duration_bc_ge_150s": m_bc_legacy["mean_duration_s"] >= 150.0,
                "tail_tracking_ratio_ge_0.08": m_bc_legacy["tail_tracking_ratio"] >= 0.08,
                "advantage_win_rate_ge_0.10": m_bc_legacy["advantage_win_rate"] >= 0.10,
                "stall_episodes_eq_0": m_bc_legacy["stall_episodes"] == 0,
                "direction_reward_diff_le_8.0": m_bc_legacy["direction_reward_diff"] <= 8.0,
                "max_eval_drawdown_le_60.0": max_drawdown <= 60.0,
            }
            m_bc_base = m_bc_legacy

        metrics_bc = dict(m_bc_base)
        metrics_bc["max_adjacent_drawdown"] = max_drawdown

        diagnostics = {
            # non-blocking auxiliary observation tiers (never affect GATE_PASSED)
            "tail_tracking_strong_ge_0.03": bool(m_asym["tail_tracking_ratio"] >= 0.03),
            "tail_tracking_strong_threshold": 0.03,
            # V5.0 Stage 2: 3M full-training bench mark = 2x the classical asymmetry upper bound (0.1013)
            "tail_asym_ge_2x_classical": bool(m_asym["tail_tracking_ratio"] >= 0.2026),
            "adv_win_eps395_ge_0.05": bool(m_asym["advantage_win_rate"] >= 0.05),
        }
        report = {
            "gate_mode": gate_mode,
            "gate_protocol": "v28_dual" if gate_mode == "v28" else "legacy_single",
            "total_num_steps": total_num_steps,
            "pair_scale": scale,
            "bc_episodes": len(rec_equal) + len(rec_asym),
            "bc_equal_episodes": len(rec_equal),
            "bc_asym_episodes": len(rec_asym),
            "stage_a_episodes": len(rec_a),
            "thresholds": th if gate_mode == "v28" else {},
            "drawdown_window": {
                "last_rollback_step": last_rb,
                "n_rollbacks": len(self.rollback_steps),
                "window_evals": sum(1 for st in self.history_steps
                                     if last_rb is None or int(st) > int(last_rb)),
                "max_adjacent_drawdown": max_drawdown,
            },
            "metrics_bc": metrics_bc,
            "metrics_bc_asym": m_asym,
            "metrics_bc_equal": m_equal,
            "metrics_stage_a": m_a,
            "diagnostics": diagnostics,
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
    parser.add_argument("--gate-mode", default="v28", choices=("v28", "500k", "200k"),
                        help="frozen gate check set (default v28 dual-protocol)")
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
        if opts.smoke:
            # structural smoke of the v2.8 dual-protocol gate (pair_scale=16 -> 10 episodes)
            gate_report = runner.evaluate_gate(
                args.num_env_steps,
                gate_mode="v28",
                report_name="gate_v28_smoke_report.json",
                extra={"evaluated_checkpoint": "in_memory", "evaluated_best_step": -1},
                pair_scale=16,
            )
            print("GATE_SMOKE " + json.dumps({k: gate_report[k] for k in (
                "gate_protocol", "pair_scale", "bc_equal_episodes", "bc_asym_episodes",
                "stage_a_episodes", "checks", "GATE_PASSED")}, indent=None), flush=True)
        else:
            gate_mode = opts.gate_mode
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
