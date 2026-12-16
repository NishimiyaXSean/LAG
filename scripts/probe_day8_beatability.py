"""Day 8 beatability probe for PursueAgent (read-only, no training, no weights).

Two modes:
  --calib : open-loop FCS calibration + airframe sustained-turn characterisation
  (default): 24-episode probe of a scripted corner-speed inner-circle lag-pursuit
             controller against the built-in PursueAgent on Stage A/B/C.

The scripted controller is a geometric policy (no learned params): bank-to-turn with
load-factor command derived from the desired turn, a corner-speed (~195-205 m/s)
energy hold, and a lag-pursuit aim point so that the nose tracks the opponent's
tail rather than the opponent itself.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.JSBSim.core.catalog import Catalog as c
from envs.JSBSim.envs.singlecombat_adv_env import SingleCombatAdvEnv

SCENARIO = "1v1/NoWeapon/vsBaseline_p2_adv"
DT = 0.2  # agent_interaction_steps / sim_freq
EPS_LIST = [100.0, 200.0, 395.8411268394256]
EPS_LABELS = {100.0: "100", 200.0: "200", 395.8411268394256: "395.84"}


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sat(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def to_action(ail, ele, rud, thr):
    """continuous [-1,1] / [0.4,0.9] -> MultiDiscrete([41,41,41,30]) indices"""
    a = int(round(sat(ail) * 20 + 20))
    e = int(round(sat(ele) * 20 + 20))
    r = int(round(sat(rud) * 20 + 20))
    t = int(round((sat(thr, 0.4, 0.9) - 0.4) * 58))
    return np.array([[a, e, r, t]], dtype=np.int64)


class CornerLagPursuit:
    """Scripted corner-speed one-circle / lag-pursuit controller (read-only probe).

    High-level geometric rule (no learned params):
      * sticky one-circle turn side (only switched after a sustained >=1.5 s opponent
        turn the other way) -> avoids the side flip-flop that stalls the turn
      * if the opponent is pointing at us (TA > 90 deg: head-on, or we are in front),
        aim at an offset point beside him so the merge becomes an offset pass / break
        turn instead of a pure head-on; if we are behind/abeam (TA <= 90 deg), aim at
        a lag point behind his tail (lag pursuit)
      * load factor: PI on measured Nz with alpha cap 14 deg (F-16 departs above
        ~20 deg); bank = acos(1/Nz_measured) so the turn stays level at whatever Nz
        the airframe can actually deliver at 6 km (CL-limited, not 9 G)
      * energy: throttle 0.9 until 265 m/s true, unload below 205 m/s
    """

    def __init__(self):
        self.psi_opp_prev = None
        self.omega_opp_f = 0.0
        self.side = None
        self.side_hold = 0.0
        self.n_max = 9.0
        self.v_target = 265.0
        self.v_min = 215.0
        self.h_ref = 6100.0
        self.ele_int = 0.0
        self.nz_f = 1.0
        self.z_int = 0.0
        self._last_ele = 0.0
        self.gentle = False

    def reset(self, env):
        self.psi_opp_prev = None
        self.omega_opp_f = 0.0
        self.side = None
        self.side_hold = 0.0
        self.ele_int = 0.0
        self.nz_f = 1.0
        self.z_int = 0.0
        self.h_ref = 6100.0
        self._last_ele = 0.0

    def observe(self, env):
        ego_id = env.task.ego_id
        enm_id = env.task.enm_id
        ego, opp = env.agents[ego_id], env.agents[enm_id]
        ep, ev = np.array(ego.get_position()), np.array(ego.get_velocity())
        op, ov = np.array(opp.get_position()), np.array(opp.get_velocity())
        rpy = np.array(ego.get_rpy())
        g = env.task.combat_reward.last_geom.get(ego_id, {})
        return {
            "ep": ep, "ev": ev, "op": op, "ov": ov,
            "roll": float(rpy[0]), "pitch": float(rpy[1]), "psi": float(rpy[2]),
            "h": float(ep[2]), "v": float(np.linalg.norm(ev)),
            "nz": -float(ego.get_property_value(c.accelerations_n_pilot_z_norm)),
            "alpha": float(ego.get_property_value(c.aero_alpha_deg)),
            "p": float(ego.get_property_value(c.velocities_p_aero_rad_sec)),
            "vc": float(ego.get_property_value(c.velocities_vc_mps)),
            "psi_opp": float(opp.get_property_value(c.attitude_heading_true_rad)),
            "ta": float(g.get("ta_deg", 90.0)),
            "ao": float(g.get("ao_deg", 90.0)),
        }

    def act(self, s):
        rel = s["op"] - s["ep"]
        d = float(np.linalg.norm(rel))
        if self.psi_opp_prev is None:
            omega = 0.0
        else:
            omega = wrap(s["psi_opp"] - self.psi_opp_prev) / DT
        self.psi_opp_prev = s["psi_opp"]
        self.omega_opp_f = 0.7 * self.omega_opp_f + 0.3 * omega

        rel_h = np.array([rel[0], rel[1]])
        ev_h = np.array([s["ev"][0], s["ev"][1]])
        cross_toward = ev_h[0] * rel_h[1] - ev_h[1] * rel_h[0]

        if self.side is None:
            self.side = 1.0 if cross_toward >= 0 else -1.0
        elif abs(self.omega_opp_f) > 0.25 and np.sign(self.omega_opp_f) != self.side:
            self.side_hold += DT
            if self.side_hold > 1.5:
                self.side = -self.side
                self.side_hold = 0.0
        else:
            self.side_hold = 0.0
        side = float(self.side)

        bearing = math.atan2(rel[1], rel[0])
        if s["ta"] > 90.0:
            # opponent pointing at us: offset pass / break turn toward his side
            off = min(350.0, 0.12 * d)
            right = np.array([math.sin(bearing + math.pi / 2.0), math.cos(bearing + math.pi / 2.0)])
            p_xy = s["op"][:2] + side * off * right
        else:
            # we are behind/abeam: lag point behind his tail
            ov_n = float(np.linalg.norm(s["ov"][:2])) + 1e-6
            lag = min(600.0, 0.40 * d)
            p_xy = s["op"][:2] - lag * s["ov"][:2] / ov_n
        d_tgt = p_xy - s["ep"][:2]
        psi_des = math.atan2(d_tgt[1], d_tgt[0])
        err = wrap(psi_des - s["psi"])
        if self.gentle:
            turn_demand = sat(abs(err) / math.radians(35.0), 0.0, 1.0)
        else:
            turn_demand = sat(abs(err) / math.radians(10.0), 0.0, 1.0)

        v = s["v"]
        if v < self.v_min:
            pull = 0.0
        elif v < self.v_target:
            pull = sat((v - self.v_min) / (self.v_target - self.v_min))
        else:
            pull = 1.0

        h_err = self.h_ref - s["h"]
        vz = s["ev"][2]
        # altitude/vz only *bias* the turn command; it must never cancel it
        alt_bias = float(np.clip(0.008 * h_err - 0.12 * vz, -1.2, 1.2))
        n_req = 1.0 + self.n_max * pull * turn_demand + alt_bias
        n_req = float(np.clip(n_req, 1.0, 9.0))
        self.ele_int = float(np.clip(self.ele_int - 0.06 * (n_req - s["nz"]), -1.0, 0.15))
        ele = sat(self.ele_int, -1.0, 0.15)
        if s["alpha"] > 14.0 and ele < 0.0:
            ele = ele * max(0.0, (22.0 - s["alpha"]) / 8.0)
        self._last_ele = ele
        self._dbg = (round(math.degrees(err),0), round(turn_demand,2), round(n_req,2))

        self.nz_f = 0.8 * self.nz_f + 0.2 * s["nz"]
        # bank-to-hold-altitude: desired vertical lift ~1g, corrected by both the
        # feed-forward bank acos(v_des/nz) and a direct vertical-g error term
        # desired vertical lift: above target -> <1g (more bank), below -> >1g
        if self.gentle:
            v_des = float(np.clip(1.0 + 0.002 * h_err - 0.04 * vz, 0.55, 1.20))
        else:
            v_des = float(np.clip(1.0 + 0.006 * h_err - 0.08 * vz, 0.35, 1.25))
        # integral trim: climbing -> more bank (less vertical lift), high -> more bank
        self.z_int = float(np.clip(self.z_int + DT * (0.006 * vz - 0.0005 * h_err), -0.5, 0.5))
        phi_mag = math.acos(min(1.0, v_des / max(1.02, self.nz_f))) + self.z_int
        phi_mag = float(np.clip(phi_mag, 0.0, 1.48))
        if self.gentle:
            phi_cmd = side * phi_mag * turn_demand
        else:
            phi_cmd = side * phi_mag * (1.0 if turn_demand > 0.02 else 0.0)
        ail = sat(0.8 * (phi_cmd - s["roll"]) - 0.04 * s["p"])
        rud = 0.0
        thr = 0.9 if v < self.v_target + 15.0 else 0.4
        if v > self.v_target + 35.0:
            thr = 0.4
        return to_action(ail, ele, rud, thr)


def step_probe(env, ctrl, seed, stage, swap, rot, trace=False, dh_m=0.0, angle_side=0):
    env.set_eval_init(seed=seed, swap=swap, stage=stage, rot_deg=rot,
                      dh_m=float(dh_m), angle_side=int(angle_side))
    env._create_records = False
    obs = env.reset()
    env.clear_eval_init()
    ctrl.reset(env)
    ego_id = env.task.ego_id
    enm_id = env.task.enm_id
    rows = []
    done = False
    info = {}
    for k in range(int(env.max_steps) + 5):
        s = ctrl.observe(env)
        action = ctrl.act(s)
        obs, rewards, dones, info = env.step(action)
        g = env.task.combat_reward.last_geom[ego_id]
        sim_e, sim_o = env.agents[ego_id], env.agents[enm_id]
        p_rate = float(sim_e.get_property_value(c.velocities_p_aero_rad_sec))
        nz_o = -float(sim_o.get_property_value(c.accelerations_n_pilot_z_norm))
        if trace and k % 5 == 0:
            print("  t=%5.1f d=%5.0f AO=%3.0f TA=%3.0f h=%5.0f V=%5.1f(Vc=%5.1f) Nz=%4.1f alpha=%4.1f ele=%+.2f roll=%4.0f side=%+.1f r=%.1f dbg=%s" % (
                k * DT, g["distance_m"], g["ao_deg"], g["ta_deg"], s["h"], s["v"], s["vc"], s["nz"],
                s["alpha"], ctrl._last_ele, math.degrees(s["roll"]), ctrl.side, float(rewards[0, 0]), getattr(ctrl, "_dbg", ())))
        rows.append([
            g["distance_m"], g["ao_deg"], g["ta_deg"], float(s["h"]),
            g["ego_speed_mps"], g["opp_speed_mps"], g["delta_es_m"], g["s_geom"],
            s["nz"], nz_o, float(sim_o.get_property_value(c.velocities_vc_mps)),
            p_rate,
        ])
        if np.all(dones):
            done = True
            break
    return rows, dict(info), done


def summarize_episode(rows, info, eps):
    a = np.array(rows, dtype=np.float64)
    d, ao, ta, h, ve, vo, des, sg, nz, nz_o, vc_o, prate = a.T
    band = (d >= 300.0) & (d <= 3000.0) & (ao < 30.0) & (ta < 60.0)
    n = len(a)
    cum_s = float(sg.sum())
    enemy_crashed = bool(info.get("enemy_crashed", False))
    win = {}
    for e in eps:
        if enemy_crashed:
            win[EPS_LABELS[e]] = 1
        elif bool(info.get("ego_crashed", False)):
            win[EPS_LABELS[e]] = 0
        else:
            win[EPS_LABELS[e]] = int(cum_s > e)
    return {
        "steps": int(n),
        "duration_s": round(n * DT, 1),
        "tail_tracking_ratio": float(band.mean()),
        "delta_s_geom": cum_s,
        "advantage_win": win,
        "ego_crashed": bool(info.get("ego_crashed", False)),
        "enemy_crashed": enemy_crashed,
        "crash_reason": info.get("crash_reason", "none"),
        "done_reason": info.get("done_reason", "unknown"),
        "min_airspeed_mps": float(info.get("min_airspeed_mps", float("nan"))),
        "dist_min_m": float(d.min()), "dist_mean_m": float(d.mean()),
        "ao_mean_deg": float(ao.mean()), "ta_mean_deg": float(ta.mean()),
        "ta_min_deg": float(ta.min()),
        "ta_p10": float(np.percentile(ta, 10)), "ta_p25": float(np.percentile(ta, 25)),
        "ta_median": float(np.percentile(ta, 50)),
        "frac_ta_lt_60": float((ta < 60).mean()), "frac_ta_lt_90": float((ta < 90).mean()),
        "frac_ao_lt_30": float((ao < 30).mean()),
        "ego_nz_mean": float(nz.mean()), "ego_nz_max": float(nz.max()),
        "opp_nz_mean": float(nz_o.mean()), "opp_nz_p95": float(np.percentile(nz_o, 95)),
        "opp_nz_max": float(nz_o.max()),
        "opp_vc_min": float(vc_o.min()), "opp_vc_mean": float(vc_o.mean()),
        "opp_dv_max_mps": float(vo.max() - vo.min()),
        "opp_dv_from_start_mps": float(vo[0] - vo.min()),
        "alt_min": float(h.min()), "alt_max": float(h.max()), "alt_mean": float(h.mean()),
    }


def calib(env):
    """Open-loop FCS/airframe characterisation on Stage C."""
    env.set_eval_init(seed=50000, swap=False, stage="C", rot_deg=0.0)
    env._create_records = False
    obs = env.reset()
    env.clear_eval_init()
    ego_id = env.task.ego_id
    sim_e, sim_o = env.agents[ego_id], env.agents[env.task.enm_id]
    print(" t(s)  cmd_ail  cmd_ele  Nz    roll(deg)  psi(deg)  Vtrue  alt(m)  p(rad/s)")
    for k in range(200):
        if k < 25:
            act = [0.0, 0.0, 0.0, 0.9]      # wings level, 5 s
        else:
            # NOTE JSBSim F-16 sign: elevator -1 = full pull (9G stop), +0.44 = push.
            # +0.44 here is therefore a full PUSH (negative-g) to show the stop.
            act = [0.0, 0.44, 0.0, 0.9]
        obs, rew, done, info = env.step(to_action(*act))
        rpy = sim_e.get_rpy()
        if k % 5 == 0:
            print("%5.1f  %6.2f  %6.2f  %5.2f  %8.1f  %7.1f  %6.1f  %6.0f  %7.3f" % (
                k * DT, act[0], act[1],
                sim_e.get_property_value(c.accelerations_n_pilot_z_norm),
                math.degrees(rpy[0]), math.degrees(rpy[2]) % 360.0,
                float(np.linalg.norm(sim_e.get_velocity())),
                float(sim_e.get_position()[2]),
                float(sim_e.get_property_value(c.velocities_p_aero_rad_sec))))
        if np.all(done):
            print("terminated at k=%d info=%s" % (k, {q: info.get(q) for q in ("crash_reason", "done_reason")}))
            break


def calib_nz(env):
    """Level-turn characterisation: hold bank=acos(1/n_tgt) and track Nz=n_tgt on a PI
    loop with a 16 deg alpha cap, 30 s at ~6.1 km. Reports attained Nz / speed /
    turn rate / radius / dBLEED over the last 10 s (this is the airframe envelope the
    scripted controller and PursueAgent both operate inside)."""
    print("n_tgt | meanNz meanAlpha  V_end  alt_end  turn_rate(deg/s)  radius(m)  dV/dt(m/s2)  maxNz")
    for n_tgt in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
        env.set_eval_init(seed=50000, swap=False, stage="C", rot_deg=0.0)
        env._create_records = False
        env.reset()
        env.clear_eval_init()
        ego_id = env.task.ego_id
        sim_e = env.agents[ego_id]
        ele = 0.0
        rec = []
        phi_t = math.acos(min(1.0, 1.0 / n_tgt))
        for k in range(150):
            nz = -float(sim_e.get_property_value(c.accelerations_n_pilot_z_norm))
            alpha = float(sim_e.get_property_value(c.aero_alpha_deg))
            roll = float(sim_e.get_property_value(c.attitude_roll_rad))
            p_rate = float(sim_e.get_property_value(c.velocities_p_aero_rad_sec))
            ele = float(np.clip(ele - 0.05 * (n_tgt - nz), -1.0, 0.15))
            if alpha > 14.0 and ele < 0.0:
                ele = ele * max(0.0, (22.0 - alpha) / 8.0)
            ail = float(np.clip(0.55 * (phi_t - roll) - 0.06 * p_rate, -1, 1))
            obs, rew, done, info = env.step(to_action(ail, ele, 0.0, 0.9))
            psi = float(sim_e.get_property_value(c.attitude_heading_true_rad))
            v = float(np.linalg.norm(sim_e.get_velocity()))
            rec.append([k * DT, nz, alpha, v, float(sim_e.get_position()[2]), psi, roll])
            if np.all(done):
                break
        a = np.array(rec)
        if len(a) < 60:
            print("%4.1f | terminated early (%s) at t=%.1f" % (n_tgt, info.get("crash_reason"), a[-1, 0]))
            continue
        tail = a[a[:, 0] >= a[-1, 0] - 10.0]
        dpsi = wrap(a[-1, 5] - tail[0, 5])
        dt = a[-1, 0] - tail[0, 0]
        omega = abs(dpsi) / max(1e-6, dt)
        v_end = tail[:, 3].mean()
        print("%4.1f | %6.2f  %6.1f   %6.1f  %5.0f    %8.1f           %6.0f     %+6.2f       %5.2f" % (
            n_tgt, tail[:, 1].mean(), tail[:, 2].mean(), v_end, tail[:, 4].mean(),
            math.degrees(omega), v_end / max(1e-6, omega) if omega > 1e-3 else float("nan"),
            (a[-1, 3] - a[0, 3]) / max(1e-6, a[-1, 0]), a[:, 1].max()))


def run_asym(env, ctrl, opts):
    """v2.8 asymmetric B/C probe: 24 episodes = 12 mirrored pairs (6 B + 6 C),
    10% of pairs from a rear-quarter angular-advantage opening; calibrates U_new and
    auto-writes the v2.8 dual-protocol gate threshold max(0.005, 0.5 * U_new)."""
    from envs.JSBSim.envs.singlecombat_adv_env import sample_asym_bc_pairs

    rng = np.random.default_rng(opts.seed_base)
    specs = sample_asym_bc_pairs(rng, 6, 6)
    episodes = []
    for i, sp in enumerate(specs):
        seed = opts.seed_base + i
        rot = float(rng.uniform(0.0, 360.0))
        for direction, swap in (("default", False), ("swapped", True)):
            rows, info, done = step_probe(env, ctrl, seed, sp["stage"], swap, rot, trace=opts.trace,
                                          dh_m=sp["dh_m"], angle_side=sp["angle_side"])
            ep = summarize_episode(rows, info, EPS_LIST)
            eff_dh = -sp["dh_m"] if swap else sp["dh_m"]
            eff_ang = -sp["angle_side"] if swap else sp["angle_side"]
            ep.update({"pair_idx": i, "stage": sp["stage"], "seed": seed, "direction": direction,
                       "swap": swap, "rot_deg": rot, "dh_cfg_m": float(sp["dh_m"]),
                       "dh_m": float(eff_dh), "angle_cfg": int(sp["angle_side"]),
                       "angle_side": int(eff_ang), "done": done})
            episodes.append(ep)
            print("[asym %s %s seed=%d dh=%+.0f ang=%+d] dur=%5.1fs tail=%.3f advwin(200)=%d "
                  "TA min/med/mean=%.0f/%.0f/%.0f TA<60=%.3f AO<30=%.3f crash=%s minV=%.0f d_min=%.0f"
                  % (sp["stage"], direction, seed, eff_dh, eff_ang, ep["duration_s"],
                     ep["tail_tracking_ratio"], ep["advantage_win"]["200"],
                     ep["ta_min_deg"], ep["ta_median"], ep["ta_mean_deg"],
                     ep["frac_ta_lt_60"], ep["frac_ao_lt_30"], ep["crash_reason"],
                     ep["min_airspeed_mps"], ep["dist_min_m"]), flush=True)

    def _mt(eps):
        return float(np.mean([e["tail_tracking_ratio"] for e in eps])) if eps else float("nan")

    by_stage = {s_: [e for e in episodes if e["stage"] == s_] for s_ in ("B", "C")}
    adv_eps = [e for e in episodes if e["angle_side"] != 0]
    pos_eps = [e for e in episodes if e["dh_m"] > 0.0 and e["angle_side"] == 0]
    neg_eps = [e for e in episodes if e["dh_m"] < 0.0 and e["angle_side"] == 0]
    u_new = _mt(episodes)
    breakdown = {
        "stage_b_pm300": {"n_episodes": len(by_stage["B"]), "tail_tracking_ratio_mean": _mt(by_stage["B"]),
                          "tail_max": float(max(e["tail_tracking_ratio"] for e in by_stage["B"]))},
        "stage_c_pm800": {"n_episodes": len(by_stage["C"]), "tail_tracking_ratio_mean": _mt(by_stage["C"]),
                          "tail_max": float(max(e["tail_tracking_ratio"] for e in by_stage["C"]))},
        "angle_advantage": {"n_episodes": len(adv_eps), "tail_tracking_ratio_mean": _mt(adv_eps)},
        "ego_energy_advantage_dh_pos": {"n_episodes": len(pos_eps), "tail_tracking_ratio_mean": _mt(pos_eps)},
        "ego_energy_disadvantage_dh_neg": {"n_episodes": len(neg_eps), "tail_tracking_ratio_mean": _mt(neg_eps)},
        "overall": {"n_episodes": len(episodes), "tail_tracking_ratio_mean": u_new},
    }
    wins = {q: float(np.mean([e["advantage_win"][q] for e in episodes])) for q in ("100", "200", "395.84")}
    wins_200 = float(np.mean([e["advantage_win"]["200"] for e in episodes]))
    ds = np.array([e["delta_s_geom"] for e in episodes])
    thr = max(0.005, 0.5 * u_new)
    result = {
        "meta": {
            "mode": "asym_bc", "scenario": SCENARIO, "opponent": opts.opponent,
            "n_pairs": len(specs), "episodes_total": len(episodes), "seed_base": opts.seed_base,
            "distribution": "Stage B dh +-[300,500] m, Stage C dh +-[300,800] m, 10% angle-advantage "
                            "openings; mirrored default/swapped pairs",
            "controller": "scripted CornerLagPursuit (same law as probe_day8_beatability.json)",
        },
        "u_new": u_new,
        "u_new_breakdown": breakdown,
        "gate_tail_threshold": thr,
        "advantage_win_rate": wins,
        "advantage_win_rate_eps200_overall": wins_200,
        "delta_s_geom": {"min": float(ds.min()), "median": float(np.median(ds)),
                         "mean": float(ds.mean()), "max": float(ds.max())},
        "episodes": episodes,
    }
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        from scripts.train_p2_adv import save_gate_thresholds
        save_gate_thresholds({"tail_tracking_ratio_min": thr})
        print("[gate] tail_tracking_ratio_min -> %.6f (= max(0.005, 0.5*U_new), U_new=%.6f)" % (thr, u_new))
    except Exception as exc:  # pragma: no cover
        print("[gate] threshold NOT written: %r" % (exc,))
    print("U_new = %.6f | B(+-300) %.4f | C(+-800) %.4f | angle-adv %.4f | dh>0 %.4f | dh<0 %.4f | thr %.6f"
          % (u_new, breakdown["stage_b_pm300"]["tail_tracking_ratio_mean"],
             breakdown["stage_c_pm800"]["tail_tracking_ratio_mean"],
             breakdown["angle_advantage"]["tail_tracking_ratio_mean"],
             breakdown["ego_energy_advantage_dh_pos"]["tail_tracking_ratio_mean"],
             breakdown["ego_energy_disadvantage_dh_neg"]["tail_tracking_ratio_mean"], thr))
    print("saved ->", opts.out)


def run_mil(env, ctrl, opts):
    """v2.8 route B probe: Script-Geom vs Mil-Pursue (max_throttle = 0.72).

    24 episodes = 12 mirrored pairs:
      4 pairs equal-energy B/C (2 B + 2 C),
      4 pairs asymmetric B/C (sample_asym_bc_pairs(rng, 2, 2), 1 angle-advantage pair),
      4 pairs Stage A.
    Reports opponent speed-loss during hard turns (dv), opponent CAS min/mean and self-crash,
    and per-group classical upper bounds U_mil (tail_tracking_ratio + multi-eps adv_win).
    """
    from envs.JSBSim.envs.singlecombat_adv_env import sample_asym_bc_pairs

    thr = float(opts.max_throttle) if opts.max_throttle is not None else 0.72
    env.set_opponent("pursue", max_throttle=thr)
    rng = np.random.default_rng(opts.seed_base)
    specs = []
    specs += [{"group": "bc_equal", "stage": "B", "dh_m": 0.0, "angle_side": 0} for _ in range(2)]
    specs += [{"group": "bc_equal", "stage": "C", "dh_m": 0.0, "angle_side": 0} for _ in range(2)]
    for sp in sample_asym_bc_pairs(rng, 2, 2):
        specs.append({"group": "bc_asym", "stage": sp["stage"], "dh_m": sp["dh_m"], "angle_side": sp["angle_side"]})
    specs += [{"group": "stage_a", "stage": "A", "dh_m": 0.0, "angle_side": 0} for _ in range(4)]

    episodes = []
    for i, sp in enumerate(specs):
        seed = opts.seed_base + i
        rot = float(rng.uniform(0.0, 360.0))
        for direction, swap in (("default", False), ("swapped", True)):
            rows, info, done = step_probe(env, ctrl, seed, sp["stage"], swap, rot, trace=opts.trace,
                                          dh_m=sp["dh_m"], angle_side=sp["angle_side"])
            ep = summarize_episode(rows, info, EPS_LIST)
            eff_dh = -sp["dh_m"] if swap else sp["dh_m"]
            eff_ang = -sp["angle_side"] if swap else sp["angle_side"]
            ep.update({"pair_idx": i, "group": sp["group"], "stage": sp["stage"], "seed": seed,
                       "direction": direction, "swap": swap, "rot_deg": rot,
                       "dh_cfg_m": float(sp["dh_m"]), "dh_m": float(eff_dh),
                       "angle_cfg": int(sp["angle_side"]), "angle_side": int(eff_ang), "done": done})
            episodes.append(ep)
            print("[mil %s %s %s seed=%d dh=%+.0f ang=%+d] tail=%.3f advwin200=%d "
                  "TA min/med/mean=%.0f/%.0f/%.0f TA<60=%.3f AO<30=%.3f "
                  "oppVc min/mean=%.0f/%.0f oppdV=%.0f oppCrash=%s egoCrash=%s minV=%.0f d_min=%.0f"
                  % (sp["group"], sp["stage"], direction, seed, eff_dh, eff_ang, ep["tail_tracking_ratio"],
                     ep["advantage_win"]["200"], ep["ta_min_deg"], ep["ta_median"], ep["ta_mean_deg"],
                     ep["frac_ta_lt_60"], ep["frac_ao_lt_30"], ep["opp_vc_min"], ep["opp_vc_mean"],
                     ep["opp_dv_max_mps"], ep["enemy_crashed"], ep["ego_crashed"], ep["min_airspeed_mps"],
                     ep["dist_min_m"]), flush=True)

    def _agg(eps):
        if not eps:
            return {"n_episodes": 0}
        out = {"n_episodes": len(eps)}
        for k in ("tail_tracking_ratio", "frac_ta_lt_60", "frac_ta_lt_90", "frac_ao_lt_30",
                  "ta_median", "ta_mean_deg", "ta_min_deg", "delta_s_geom",
                  "opp_vc_min", "opp_vc_mean", "opp_dv_max_mps", "opp_dv_from_start_mps",
                  "opp_nz_mean", "opp_nz_p95", "opp_nz_max", "min_airspeed_mps",
                  "ego_nz_mean", "ego_nz_max", "dist_min_m", "dist_mean_m"):
            v = [float(e[k]) for e in eps]
            out[k] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
        for q in ("100", "200", "395.84"):
            out["advantage_win_rate_eps" + q] = float(np.mean([e["advantage_win"][q] for e in eps]))
        out["ego_crash_rate"] = float(np.mean([e["ego_crashed"] for e in eps]))
        out["low_altitude_crash_rate"] = float(np.mean([e["crash_reason"] == "LowAltitude" for e in eps]))
        out["opp_self_crash_rate"] = float(np.mean([e["enemy_crashed"] for e in eps]))
        return out

    groups = {g: [e for e in episodes if e["group"] == g] for g in ("bc_equal", "bc_asym", "stage_a")}
    groups["overall"] = episodes
    aggs = {g: _agg(v) for g, v in groups.items()}
    u_mil = {g: float(np.mean([e["tail_tracking_ratio"] for e in v])) for g, v in groups.items()}
    opp = episodes
    result = {
        "meta": {
            "mode": "mil_pursue", "scenario": SCENARIO, "opponent": "pursue",
            "max_throttle": thr, "pursue_max_throttle_idx": int(np.floor((thr - 0.4) * 58.0)),
            "n_pairs": len(specs), "episodes_total": len(episodes), "seed_base": opts.seed_base,
            "distribution": "4 pairs equal BC (2B+2C) + 4 pairs asym BC (2B+2C, 10% angle adv) "
                            "+ 4 pairs Stage A; mirrored default/swapped",
            "controller": "scripted CornerLagPursuit (default geometric law)",
        },
        "u_mil": u_mil,
        "groups": aggs,
        "opponent_stats": {
            "self_crash_rate": float(np.mean([e["enemy_crashed"] for e in opp])),
            "vc_min_min": float(min(e["opp_vc_min"] for e in opp)),
            "vc_min_mean": float(np.mean([e["opp_vc_min"] for e in opp])),
            "vc_mean_mean": float(np.mean([e["opp_vc_mean"] for e in opp])),
            "dv_max_mean": float(np.mean([e["opp_dv_max_mps"] for e in opp])),
            "dv_max_max": float(max(e["opp_dv_max_mps"] for e in opp)),
            "dv_from_start_mean": float(np.mean([e["opp_dv_from_start_mps"] for e in opp])),
            "nz_mean": float(np.mean([e["opp_nz_mean"] for e in opp])),
            "nz_p95_mean": float(np.mean([e["opp_nz_p95"] for e in opp])),
            "nz_max_max": float(max(e["opp_nz_max"] for e in opp)),
        },
        "episodes": episodes,
    }
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== MIL-PURSUE (max_throttle=%.2f, idx<=%d) ===" % (thr, result["meta"]["pursue_max_throttle_idx"]))
    for g in ("bc_equal", "bc_asym", "stage_a", "overall"):
        a = aggs[g]
        print("%-8s n=%2d | U_mil(tail)=%.4f | advwin 100/200/395=%.3f/%.3f/%.3f | "
              "TA<60=%.3f AO<30=%.3f | oppVc min/mean=%.0f/%.0f oppdV(max/mean)=%.0f/%.0f oppCrash=%.2f | egoCrash=%.2f"
              % (g, a["n_episodes"], u_mil[g], a["advantage_win_rate_eps100"], a["advantage_win_rate_eps200"],
                 a["advantage_win_rate_eps395.84"], a["frac_ta_lt_60"]["mean"], a["frac_ao_lt_30"]["mean"],
                 a["opp_vc_min"]["min"], a["opp_vc_mean"]["mean"], a["opp_dv_max_mps"]["max"],
                 a["opp_dv_max_mps"]["mean"], a["opp_self_crash_rate"], a["ego_crash_rate"]))
    print("opponent_stats:", json.dumps(result["opponent_stats"]))
    print("saved ->", opts.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--calib-nz", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mil", action="store_true",
                    help="v2.8 route B: Mil-Pursue feasibility suite (24 ep = equal BC 8 + asym BC 8 + Stage A 8)")
    ap.add_argument("--max-throttle", type=float, default=None,
                    help="override pursue_max_throttle for the built-in pursuer (0.72 Mil / 0.90 legacy AB)")
    ap.add_argument("--asym", action="store_true",
                    help="v2.8 energy-asymmetric B/C distribution (24 episodes = 12 pairs, 10% angle-advantage openings)")
    ap.add_argument("--gentle", action="store_true",
                    help="opt-in proportional steering variant (supplementary ceiling estimate only)")
    ap.add_argument("--opponent", choices=("pursue", "maneuver"), default="pursue",
                    help="built-in baseline opponent (read-only swap of task.baseline_agent)")
    ap.add_argument("--seed-base", type=int, default=60000)
    ap.add_argument("--episodes-per-stage", type=int, default=8)
    ap.add_argument("--dump-trace", type=Path, default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--single", default=None, help="single episode: stage,seed,swap e.g. C,60000,0")
    opts = ap.parse_args()

    env = SingleCombatAdvEnv(SCENARIO)
    if opts.opponent != "pursue":
        # runtime-only swap of the built-in opponent; config files untouched
        env.set_opponent(opts.opponent)
    elif opts.max_throttle is not None:
        env.set_opponent("pursue", max_throttle=opts.max_throttle)
    if opts.out is None:
        probe_dir = ROOT / "scripts/results/p2_adv"
        if opts.mil:
            opts.out = probe_dir / "probe_day8_mil_pursue.json"
        elif opts.asym:
            opts.out = probe_dir / "probe_day8_asym_pursue.json"
        else:
            opts.out = probe_dir / (
                ("probe_day8_beatability.json" if opts.opponent == "pursue" else "probe_day8_maneuver.json")
                if not opts.gentle else
                ("probe_day8_beatability_gentle.json" if opts.opponent == "pursue" else "probe_day8_maneuver_gentle.json"))
    ctrl = CornerLagPursuit()
    ctrl.gentle = bool(opts.gentle)
    try:
        if opts.calib:
            calib(env)
            return
        if opts.calib_nz:
            calib_nz(env)
            return

        if opts.single:
            stg, sd, sw = opts.single.split(",")
            rows, info, done = step_probe(env, ctrl, int(sd), stg, bool(int(sw)), 33.0, trace=True)
            ep = summarize_episode(rows, info, EPS_LIST)
            print(json.dumps(ep, indent=2))
            return

        if opts.mil:
            run_mil(env, ctrl, opts)
            return

        if opts.asym:
            run_asym(env, ctrl, opts)
            return

        episodes = []
        ta_pool = {"A": [], "B": [], "C": []}
        ao_pool = {"A": [], "B": [], "C": []}
        band_pool = {"A": [], "B": [], "C": []}
        pair_counter = 0
        rng = np.random.default_rng(opts.seed_base)
        n_pairs = max(1, opts.episodes_per_stage // 2)
        for stage in ("A", "B", "C"):
            for _ in range(n_pairs):
                seed = opts.seed_base + pair_counter
                rot = float(rng.uniform(0.0, 360.0))
                pair_counter += 1
                for direction, swap in (("default", False), ("swapped", True)):
                    rows, info, done = step_probe(env, ctrl, seed, stage, swap, rot, trace=opts.trace)
                    ep = summarize_episode(rows, info, EPS_LIST)
                    a_ = np.array(rows, dtype=np.float64)
                    ta_pool[stage].extend(a_[:, 2].tolist())
                    ao_pool[stage].extend(a_[:, 1].tolist())
                    band_pool[stage].extend(((a_[:, 0] >= 300) & (a_[:, 0] <= 3000) & (a_[:, 1] < 30) & (a_[:, 2] < 60)).astype(float).tolist())
                    ep.update({"stage": stage, "seed": seed, "direction": direction,
                               "swap": swap, "rot_deg": rot, "done": done})
                    episodes.append(ep)
                    print("[%s %s seed=%d rot=%.0f] dur=%5.1fs tail=%.3f advwin(200)=%d "
                          "TA min/med/mean=%.0f/%.0f/%.0f TA<60=%.3f crash=%s minV=%.0f d_min=%.0f"
                          % (stage, direction, seed, rot, ep["duration_s"],
                             ep["tail_tracking_ratio"], ep["advantage_win"]["200"],
                             ep["ta_min_deg"], ep["ta_median"], ep["ta_mean_deg"],
                             ep["frac_ta_lt_60"], ep["crash_reason"], ep["min_airspeed_mps"],
                             ep["dist_min_m"]), flush=True)
                if opts.dump_trace is not None:
                    pass

        def agg(eps):
            if not eps:
                return {}
            keys_num = ["tail_tracking_ratio", "duration_s", "min_airspeed_mps",
                        "ta_min_deg", "ta_p10", "ta_p25", "ta_median", "ta_mean_deg",
                        "frac_ta_lt_60", "frac_ta_lt_90", "frac_ao_lt_30",
                        "ego_nz_mean", "ego_nz_max", "opp_nz_mean", "opp_nz_p95", "opp_nz_max",
                        "opp_vc_min", "opp_vc_mean", "dist_mean_m", "delta_s_geom"]
            out = {"n_episodes": len(eps)}
            for k in keys_num:
                vals = [e[k] for e in eps]
                out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                          "min": float(np.min(vals)), "max": float(np.max(vals))}
            for e in EPS_LIST:
                out[f"advantage_win_rate_eps{EPS_LABELS[e]}"] = float(np.mean([e_["advantage_win"][EPS_LABELS[e]] for e_ in eps]))
            out["low_altitude_crash_rate"] = float(np.mean([e_["crash_reason"] == "LowAltitude" for e_ in eps]))
            out["any_crash_rate"] = float(np.mean([e_["ego_crashed"] for e_ in eps]))
            out["enemy_crash_rate"] = float(np.mean([e_["enemy_crashed"] for e_ in eps]))
            out["mean_min_airspeed_mps"] = float(np.mean([e_["min_airspeed_mps"] for e_ in eps]))
            return out

        by_stage = {s: agg([e for e in episodes if e["stage"] == s]) for s in ("A", "B", "C")}
        bcs = [e for e in episodes if e["stage"] in ("B", "C")]

        def agg_pool(eps):
            return {"n": len(eps),
                    "ta_min": float(min(e["ta_min_deg"] for e in eps)),
                    "tail_tracking_ratio": float(np.mean([e["tail_tracking_ratio"] for e in eps]))}

        pooled = {}
        for s_ in ("A", "B", "C"):
            t_ = np.array(ta_pool[s_])
            pooled[s_] = {
                "n_steps": int(len(t_)),
                "ta_min": float(t_.min()), "ta_p10": float(np.percentile(t_, 10)),
                "ta_p25": float(np.percentile(t_, 25)), "ta_median": float(np.percentile(t_, 50)),
                "ta_mean": float(t_.mean()),
                "frac_ta_lt_60": float((t_ < 60).mean()), "frac_ta_lt_90": float((t_ < 90).mean()),
                "frac_ao_lt_30": float((np.array(ao_pool[s_]) < 30).mean()),
                "tail_tracking_ratio_pooled": float(np.mean(band_pool[s_])),
            }
        t_all = np.array(ta_pool["A"] + ta_pool["B"] + ta_pool["C"])
        pooled["OVERALL"] = {
            "n_steps": int(len(t_all)),
            "ta_min": float(t_all.min()), "ta_p10": float(np.percentile(t_all, 10)),
            "ta_p25": float(np.percentile(t_all, 25)), "ta_median": float(np.percentile(t_all, 50)),
            "ta_mean": float(t_all.mean()),
            "frac_ta_lt_60": float((t_all < 60).mean()), "frac_ta_lt_90": float((t_all < 90).mean()),
            "frac_ao_lt_30": float((np.array(ao_pool["A"] + ao_pool["B"] + ao_pool["C"]) < 30).mean()),
            "tail_tracking_ratio_pooled": float(np.mean(band_pool["A"] + band_pool["B"] + band_pool["C"])),
        }
        bcs = [e for e in episodes if e["stage"] in ("B", "C")]
        result = {
            "meta": {
                "scenario": SCENARIO, "opponent": opts.opponent,
                "stages": {"A": "8 episodes", "B": "8 episodes", "C": "8 episodes"},
                "episodes_total": len(episodes),
                "seed_base": opts.seed_base,
                "controller": "scripted CornerLagPursuit (corner speed ~200 m/s, 8.5G target, "
                              "lag point 0.45d<=700m, level-turn bank=acos(1/n))",
                "note": "perfect-state scripted witness; no learned weights used",
            },
            "pooled_stepwise": pooled,
            "stage_A": by_stage["A"], "stage_B": by_stage["B"], "stage_C": by_stage["C"],
            "stage_BC_gate_metrics": agg(bcs),
            "overall": agg(episodes),
            "episodes": episodes,
        }
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("\n=== STAGE SUMMARY ===")
        for s in ("A", "B", "C"):
            a = by_stage[s]
            print("Stage %s | tail=%.3f advwin100/200/395=%.2f/%.2f/%.2f crash=%.2f minV=%.0f "
                  "TA min/p10/med/mean=%.0f/%.0f/%.0f/%.0f TA<60=%.3f TA<90=%.3f oppNz p95/max=%.1f/%.1f oppVcMin=%.0f"
                  % (s, a["tail_tracking_ratio"]["mean"],
                     a["advantage_win_rate_eps100"], a["advantage_win_rate_eps200"],
                     a["advantage_win_rate_eps395.84"], a["any_crash_rate"],
                     a["mean_min_airspeed_mps"], a["ta_min_deg"]["mean"], a["ta_p10"]["mean"],
                     a["ta_median"]["mean"], a["ta_mean_deg"]["mean"],
                     a["frac_ta_lt_60"]["mean"], a["frac_ta_lt_90"]["mean"],
                     a["opp_nz_p95"]["mean"], a["opp_nz_max"]["max"], a["opp_vc_min"]["min"]))
        a = result["overall"]
        print("OVERALL | tail=%.3f advwin100/200/395=%.2f/%.2f/%.2f low_alt_crash=%.2f minV=%.0f"
              % (a["tail_tracking_ratio"]["mean"], a["advantage_win_rate_eps100"],
                 a["advantage_win_rate_eps200"], a["advantage_win_rate_eps395.84"],
                 a["low_altitude_crash_rate"], a["mean_min_airspeed_mps"]))
        print("saved ->", opts.out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
