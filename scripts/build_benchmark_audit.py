"""Assemble the V5.0 Stage-2 benchmark audit: opponent (AB-Pursue 0.90 vs Mil-Pursue 0.72)
x model (Script-Geom / Day1-336k / v2.7 / v2.8@AB-Pursue / v2.8@Mil-300k).

Reads already-written gate reports / probe JSONs (never re-evaluates) and writes
scripts/results/p2_adv/benchmark_audit_ab_vs_mil.json + prints a compact table.

Usage (WSL Ubuntu, conda lag):
  python scripts/build_benchmark_audit.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "scripts" / "results" / "p2_adv"
DAY1 = ROOT / "scripts/results/day1-eval-20261207-aa8x3l/formal/checkpoints/step_0336000"

MODELS = [
    {
        "key": "Script-Geom", "kind": "probe",
        "ab": RES / "probe_day8_mil_pursue_ab.json",
        "mil": RES / "probe_day8_mil_pursue.json",
    },
    {
        "key": "Day1-336k", "kind": "gate",
        "ab": DAY1 / "gate_v28_ab_report.json",
        "mil": DAY1 / "gate_v28_mil_report.json",
    },
    {
        "key": "v2.7", "kind": "gate",
        "ab": RES / "p2-adv-1500000-pn8qcpfk" / "gate_v28_ab_report.json",
        "mil": RES / "p2-adv-1500000-pn8qcpfk" / "gate_v28_mil_report.json",
        "ab_fallback_legacy": RES / "p2-adv-1500000-pn8qcpfk" / "gate_1500k_report.json",
    },
    {
        "key": "v2.8@AB-Pursue", "kind": "gate",
        "ab": RES / "p2-adv-1500000-ikz52x39" / "gate_1500k_report.json",
        "mil": RES / "p2-adv-1500000-ikz52x39" / "gate_v28_mil_report.json",
    },
    {
        "key": "v2.8@Mil-300k", "kind": "gate",
        "ab": RES / "p2-adv-300000-ikk1ebgd" / "gate_v28_ab_report.json",
        "mil": RES / "p2-adv-300000-ikk1ebgd" / "gate_300k_report.json",
    },
]


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def _drawdown_of(d: dict):
    """Steady-window drawdown when a rolling-eval window exists, else the reported fallback."""
    dw = d.get("drawdown_window") or {}
    if int(dw.get("window_evals", 0) or 0) > 0:
        return dw.get("max_adjacent_drawdown")
    return d.get("metrics_bc", {}).get("max_adjacent_drawdown")


def _gate_cell(path: Path) -> dict:
    """Normalise one 192-episode gate report (v28 dual or legacy single)."""
    if not path.exists():
        return {"available": False, "source": _rel(path)}
    d = json.loads(path.read_text(encoding="utf-8"))
    dual = "metrics_bc_asym" in d and "metrics_bc_equal" in d
    cell = {
        "available": True,
        "source": _rel(path),
        "protocol": d.get("gate_protocol", "legacy_single"),
        "gate_mode": d.get("gate_mode"),
        "total_num_steps": d.get("total_num_steps"),
        "evaluated_checkpoint": d.get("evaluated_checkpoint"),
        "evaluated_best_step": d.get("evaluated_best_step"),
        "GATE_PASSED": d.get("GATE_PASSED"),
    }
    if dual:
        a, e, s = d["metrics_bc_asym"], d["metrics_bc_equal"], d["metrics_stage_a"]
        cell.update({
            "n_episodes": {"bc_asym": a.get("n_episodes"), "bc_equal": e.get("n_episodes"),
                           "stage_a": s.get("n_episodes")},
            "tail_tracking_ratio": {"bc_asym": a.get("tail_tracking_ratio"),
                                    "bc_equal": e.get("tail_tracking_ratio"),
                                    "stage_a": s.get("tail_tracking_ratio")},
            "advantage_win_rate": {"eps100": a.get("advantage_win_rate_eps100"),
                                   "eps200": a.get("advantage_win_rate_eps200"),
                                   "eps395.84": a.get("advantage_win_rate")},
            "stall_episodes": {"bc_asym": a.get("stall_episodes"), "bc_equal": e.get("stall_episodes"),
                               "stage_a": s.get("stall_episodes")},
            "low_altitude_crash_rate": {"bc_asym": a.get("low_altitude_crash_rate"),
                                        "bc_equal": e.get("low_altitude_crash_rate"),
                                        "stage_a": s.get("low_altitude_crash_rate")},
            "direction_reward_diff": {"bc_asym": a.get("direction_reward_diff"),
                                      "stage_a": s.get("direction_reward_diff")},
            "max_adjacent_drawdown": _drawdown_of(d),
            "mean_min_airspeed_mps": {"bc_asym": a.get("mean_min_airspeed_mps"),
                                      "bc_equal": e.get("mean_min_airspeed_mps"),
                                      "stage_a": s.get("mean_min_airspeed_mps")},
            "angle_advantage_episodes": a.get("angle_advantage_episodes"),
            "mean_abs_init_dh_m": a.get("mean_abs_init_dh_m"),
            "diagnostics": d.get("diagnostics"),
            "checks": d.get("checks"),
        })
    else:
        b, s = d.get("metrics_bc", {}), d.get("metrics_stage_a", {})
        cell.update({
            "protocol": "legacy_single",
            "n_episodes": {"legacy_bc": d.get("bc_episodes"), "stage_a": d.get("stage_a_episodes")},
            "tail_tracking_ratio": {"bc_asym": None, "bc_equal": b.get("tail_tracking_ratio"),
                                    "stage_a": s.get("tail_tracking_ratio")},
            "advantage_win_rate": {"eps100": None, "eps200": None,
                                   "eps395.84": b.get("advantage_win_rate")},
            "stall_episodes": {"bc_asym": None, "bc_equal": b.get("stall_episodes"), "stage_a": None},
            "low_altitude_crash_rate": {"bc_asym": None, "bc_equal": b.get("low_altitude_crash_rate"),
                                        "stage_a": s.get("low_altitude_crash_rate")},
            "direction_reward_diff": {"bc_asym": None, "stage_a": None},
            "max_adjacent_drawdown": b.get("max_adjacent_drawdown"),
            "drawdown_window": d.get("drawdown_window"),
            "note": "legacy single-protocol report (equal-energy B/C pooled, 128 ep; 64 A ep); no asym split",
        })
    return cell


def _probe_cell(path: Path, thr: float) -> dict:
    """Normalise one --mil 24-episode probe JSON (8 equal BC + 8 asym BC + 8 Stage A)."""
    if not path.exists():
        return {"available": False, "source": _rel(path)}
    d = json.loads(path.read_text(encoding="utf-8"))
    g = d["groups"]

    def _t(k):
        return g[k]["tail_tracking_ratio"]["mean"] if k in g else None

    def _w(k, q):
        key = "advantage_win_rate_eps" + q
        return g[k].get(key) if k in g else None

    a = g.get("bc_asym", {})
    e = g.get("bc_equal", {})
    s = g.get("stage_a", {})
    return {
        "available": True,
        "source": _rel(path),
        "protocol": "probe_24_episodes (8 equal BC + 8 asym BC + 8 Stage A)",
        "max_throttle": d.get("meta", {}).get("max_throttle"),
        "n_episodes": {"bc_asym": a.get("n_episodes"), "bc_equal": e.get("n_episodes"),
                       "stage_a": s.get("n_episodes")},
        "tail_tracking_ratio": {"bc_asym": _t("bc_asym"), "bc_equal": _t("bc_equal"),
                                "stage_a": _t("stage_a")},
        "advantage_win_rate": {"eps100": _w("bc_asym", "100"), "eps200": _w("bc_asym", "200"),
                               "eps395.84": _w("bc_asym", "395.84")},
        "stall_episodes": {"bc_asym": None, "bc_equal": None, "stage_a": None},
        "low_altitude_crash_rate": {"bc_asym": a.get("low_altitude_crash_rate"),
                                    "bc_equal": e.get("low_altitude_crash_rate"),
                                    "stage_a": s.get("low_altitude_crash_rate")},
        "ego_crash_rate": {"bc_asym": a.get("ego_crash_rate"), "bc_equal": e.get("ego_crash_rate"),
                           "stage_a": s.get("ego_crash_rate")},
        "opponent_stats": d.get("opponent_stats"),
        "u_mil": d.get("u_mil"),
    }


def main():
    thr_path = ROOT / "scripts" / "gate_v28_thresholds.json"
    thresholds = json.loads(thr_path.read_text(encoding="utf-8")) if thr_path.exists() else {}
    out = {"meta": {
        "title": "V5.0 Stage 2 benchmark audit: opponent (AB 0.90 vs Mil 0.72) x model",
        "thresholds": thresholds,
        "route_b": "PursueAgent max_throttle=0.72 (idx<=18), same control law / weights",
        "gate_protocol": "192 episodes = bc_equal 64 + bc_asym 64 + stage_a 64 (v28_dual); probes are 24 episodes",
    }, "models": {}}
    for m in MODELS:
        key = m["key"]
        cell_mil = (_probe_cell(m["mil"], 0.72) if m["kind"] == "probe" else _gate_cell(m["mil"]))
        ab_path = m["ab"]
        if m["kind"] == "probe":
            cell_ab = _probe_cell(ab_path, 0.90)
        else:
            if not Path(ab_path).exists() and m.get("ab_fallback_legacy"):
                ab_path = m["ab_fallback_legacy"]
            cell_ab = _gate_cell(ab_path)
        out["models"][key] = {"AB-Pursue_0.90": cell_ab, "Mil-Pursue_0.72": cell_mil}

    out_path = RES / "benchmark_audit_ab_vs_mil.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # compact table
    def fmt(v, nd=3):
        return "  --  " if v is None else ("%6.*f" % (nd, v))

    hdr = "%-16s %-6s | %-24s | %-22s | %s" % (
        "model", "opp", "tail bc_asym/equal/A", "advwin 100/200/395", "stall(a/e/A) crash(a) draw")
    print(hdr)
    print("-" * len(hdr))
    for key, d in out["models"].items():
        for opp in ("AB-Pursue_0.90", "Mil-Pursue_0.72"):
            c = d[opp]
            if not c.get("available"):
                print("%-16s %-6s | (report missing: %s)" % (key, "AB" if "0.90" in opp else "Mil", c["source"]))
                continue
            t = c["tail_tracking_ratio"]
            w = c["advantage_win_rate"]
            st = c["stall_episodes"]
            cr = c["low_altitude_crash_rate"]
            print("%-16s %-6s | %s / %s / %s | %s / %s / %s | %s/%s/%s  %s  %s" % (
                key, "AB" if "0.90" in opp else "Mil",
                fmt(t["bc_asym"]), fmt(t["bc_equal"]), fmt(t["stage_a"]),
                fmt(w["eps100"]), fmt(w["eps200"]), fmt(w["eps395.84"]),
                st["bc_asym"], st["bc_equal"], st["stage_a"],
                fmt(cr["bc_asym"], 2), fmt(c.get("max_adjacent_drawdown"), 1)))
    print("saved ->", out_path)


if __name__ == "__main__":
    main()
