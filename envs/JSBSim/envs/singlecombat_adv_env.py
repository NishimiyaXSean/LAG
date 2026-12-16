"""1v1 NoWeapon SingleCombatEnv with orientation-symmetric / energy-asymmetric curriculum.

v2.8 adds the energy-asymmetric axis on top of the [0, 360) azimuth rotation and the
+-150 m anti-collinear lateral offset:
  * training sampler: Stage B injects dh in +-[300, 500] m, Stage C in +-[300, 800] m
    (sign 50/50, so the population mean energy advantage stays exactly zero);
  * 10% of Stage B/C episodes open from a rear-quarter angular-advantage geometry
    (TA < 90 for the advantaged side, assigned to ego or enemy 50/50);
  * a paired (default, swapped) evaluation swaps the entire initial state, so the
    energy sign (+dh <-> -dh) and the angular-advantage side flip together.
"""
import copy
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..tasks.singlecombat_adv_task import SingleCombatAdvTask
from ..utils.flight_geometry import lla_to_neu, neu_to_lla, rotate_neu_and_heading
from .singlecombat_env import SingleCombatEnv


def sample_asym_bc_pairs(rng, n_pairs_b: int, n_pairs_c: int, adv_frac: float = 0.10) -> List[Dict]:
    """Deterministic asymmetric B/C pair specs for the dual-protocol gate and probe.

    Returns a list of dicts ``{"stage", "dh_m", "angle_side"}`` where ``dh_m`` is the
    canonical (un-swapped) altitude difference ego - enemy, and ``angle_side`` is
    +1 (ego rear-quarter advantaged) / -1 (enemy advantaged) / 0 (no advantage).
    A pair is evaluated twice with the same spec and ``swap=False/True``; the env's
    swap exchanges the initial states, flipping both signs (mirror invariance).
    """
    specs: List[Dict] = []
    for stage, n, lo, hi in (("B", int(n_pairs_b), 300.0, 500.0), ("C", int(n_pairs_c), 300.0, 800.0)):
        for _ in range(max(0, int(n))):
            mag = float(rng.uniform(lo, hi))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            specs.append({"stage": stage, "dh_m": sign * mag, "angle_side": 0})
    n_pairs = len(specs)
    if n_pairs == 0:
        return specs
    n_adv = max(1, int(round(float(adv_frac) * n_pairs)))
    idx = np.unique(np.round(np.linspace(0, n_pairs - 1, n_adv)).astype(int))
    first = 1 if rng.random() < 0.5 else -1
    for k, j in enumerate(idx):
        specs[int(j)]["angle_side"] = int(first if (k % 2 == 0) else -first)
    return specs


class SingleCombatAdvEnv(SingleCombatEnv):
    def __init__(self, config_name: str):
        self._training_progress = 0.0
        self._eval_override: Optional[dict] = None
        self._rng = np.random.default_rng(1)
        self._base_init_states = {}
        self.initial_asym: Dict = {
            "stage": "C", "swap": False, "dh_cfg_m": 0.0, "angle_cfg": 0,
            "dh_m": 0.0, "angle_side": 0,
        }
        super().__init__(config_name)
        for uid, sim in self._jsbsims.items():
            self._base_init_states[uid] = copy.deepcopy(sim.init_state)

    def load_task(self):
        taskname = getattr(self.config, "task", None)
        if taskname == "singlecombat_adv":
            self.task = SingleCombatAdvTask(self.config)
        else:
            super().load_task()

    def seed(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

    def set_training_progress(self, progress: float):
        self._training_progress = float(np.clip(progress, 0.0, 1.0))

    def set_eval_init(self, seed: int, swap: bool, stage: str = "C", rot_deg: float = 0.0,
                      dh_m: float = 0.0, angle_side: int = 0):
        self._eval_override = {
            "seed": int(seed),
            "swap": bool(swap),
            "stage": str(stage),
            "rot_deg": float(rot_deg),
            "dh_m": float(dh_m),
            "angle_side": int(angle_side),
        }

    def clear_eval_init(self):
        self._eval_override = None

    def set_opponent(self, name: str = None, max_throttle: float = None):
        """(Re)build the built-in baseline opponent (read-only probe / eval helper).

        name defaults to config.baseline_type; max_throttle overrides the configured
        pursue_max_throttle (0.72 = military-power Mil-Pursue, 0.90 = legacy AB-Pursue).
        Config files are never modified by this call.
        """
        name = name or str(getattr(self.config, "baseline_type", "pursue"))
        agent = self.task.load_agent(name, max_throttle=max_throttle)
        self.task.baseline_agent = agent
        return agent

    def _sample_stage(self) -> str:
        mode = getattr(self.config, "curriculum_mode", "3stage")
        if mode != "3stage":
            return "C"
        p = self._training_progress
        if p < 0.35:
            probs = [0.75, 0.20, 0.05]
        elif p < 0.70:
            probs = [0.15, 0.65, 0.20]
        else:
            probs = [0.05, 0.20, 0.75]
        return str(self._rng.choice(["A", "B", "C"], p=probs))

    def _sample_asym(self, stage: str) -> Tuple[float, int]:
        """Energy-asymmetric + occasional rear-quarter angular-advantage opening."""
        if stage not in ("B", "C"):
            return 0.0, 0
        cfg = self.config
        if not bool(getattr(cfg, "energy_asym_enable", True)):
            return 0.0, 0
        default_range = (300.0, 500.0) if stage == "B" else (300.0, 800.0)
        rng_pair = getattr(cfg, "stage_%s_dh_range" % stage.lower(), default_range)
        lo, hi = float(rng_pair[0]), float(rng_pair[1])
        mag = float(self._rng.uniform(lo, hi))
        dh = mag if self._rng.random() < 0.5 else -mag
        p_adv = float(getattr(cfg, "angle_advantage_prob", 0.10))
        angle_side = 0
        if p_adv > 0.0 and self._rng.random() < p_adv:
            angle_side = 1 if self._rng.random() < 0.5 else -1
        return float(dh), int(angle_side)

    def _apply_initial_geometry(self, stage: str, swap: bool, rot_deg: float,
                                dh_m: float = 0.0, angle_side: int = 0):
        ego_id = self.ego_ids[0]
        enm_id = self.enm_ids[0]
        center = getattr(self.config, "battle_field_center", [120.0, 60.0, 0.0])
        ref_lon, ref_lat, ref_alt = float(center[0]), float(center[1]), float(center[2]) if len(center) > 2 else 0.0

        ego_state = copy.deepcopy(self._base_init_states[ego_id])
        enm_state = copy.deepcopy(self._base_init_states[enm_id])

        if angle_side != 0:
            # Rear-quarter angular-advantage opening (v2.8 curriculum, B/C only).
            # Canonical frame: the disadvantaged aircraft flies north from the origin;
            # the advantaged one sits behind at 1200-2200 m, 30-55 deg off the six
            # o'clock line, nose on the disadvantaged aircraft (AO = 0, TA = beta < 60).
            base_alt_m = 6096.0
            dist = float(self._rng.uniform(1200.0, 2200.0))
            beta = float(self._rng.uniform(30.0, 55.0))
            lat_side = 1.0 if self._rng.random() < 0.5 else -1.0
            bearing = math.radians(180.0 + lat_side * beta)  # disadv -> adv
            adv_n, adv_e = dist * math.cos(bearing), dist * math.sin(bearing)
            adv_psi = (math.degrees(bearing) + 180.0) % 360.0
            dis_n, dis_e, dis_psi = 0.0, 0.0, 0.0
            if angle_side > 0:
                p1_n, p1_e, p1_u, psi1 = adv_n, adv_e, base_alt_m, adv_psi
                p2_n, p2_e, p2_u, psi2 = dis_n, dis_e, base_alt_m, dis_psi
            else:
                p1_n, p1_e, p1_u, psi1 = dis_n, dis_e, base_alt_m, dis_psi
                p2_n, p2_e, p2_u, psi2 = adv_n, adv_e, base_alt_m, adv_psi
            p1_u += 0.5 * dh_m
            p2_u -= 0.5 * dh_m
            if swap:
                p1_n, p1_e, p1_u, psi1, p2_n, p2_e, p2_u, psi2 = (
                    p2_n, p2_e, p2_u, psi2, p1_n, p1_e, p1_u, psi1
                )
            for st, (nn, ee, uu, ppsi) in zip(
                (ego_state, enm_state),
                [(p1_n, p1_e, p1_u, psi1), (p2_n, p2_e, p2_u, psi2)],
            ):
                rn, re, rpsi = rotate_neu_and_heading(nn, ee, ppsi, rot_deg)
                lon, lat, alt = neu_to_lla(rn, re, uu, ref_lon, ref_lat, ref_alt)
                st["ic_long_gc_deg"] = lon
                st["ic_lat_geod_deg"] = lat
                st["ic_h_sl_ft"] = alt / 0.3048
                st["ic_psi_true_deg"] = rpsi
                st["ic_u_fps"] = 800.0
        elif stage == "C":
            # Neutral head-on baseline geometry (~5550m separation, 20000 ft) plus a
            # symmetric lateral offset (+-lateral m) applied in the local NEU frame
            # BEFORE swap and azimuth rotation. The offset removes the exactly-collinear
            # singularity where side_flag (sign of the horizontal cross product) is
            # decided by float round-off, while keeping full [0, 360) azimuth symmetry.
            lateral_m = float(getattr(self.config, "stage_c_lateral_offset_m", 150.0))
            local = []
            for st in (ego_state, enm_state):
                n, e, u = lla_to_neu(
                    st["ic_long_gc_deg"],
                    st["ic_lat_geod_deg"],
                    st["ic_h_sl_ft"] * 0.3048,
                    ref_lon,
                    ref_lat,
                    ref_alt,
                )
                local.append([float(n), float(e), float(u), float(st["ic_psi_true_deg"])])
            local[0][1] -= lateral_m
            local[1][1] += lateral_m
            # v2.8 energy asymmetry: ego - enemy altitude difference = dh_m (before swap)
            local[0][2] += 0.5 * dh_m
            local[1][2] -= 0.5 * dh_m
            if swap:
                local[0], local[1] = local[1], local[0]
            for st, (nn, ee, uu, ppsi) in zip((ego_state, enm_state), local):
                rn, re, rpsi = rotate_neu_and_heading(nn, ee, ppsi, rot_deg)
                lon, lat, alt = neu_to_lla(rn, re, uu, ref_lon, ref_lat, ref_alt)
                st["ic_long_gc_deg"] = lon
                st["ic_lat_geod_deg"] = lat
                st["ic_h_sl_ft"] = alt / 0.3048
                st["ic_psi_true_deg"] = rpsi
        else:
            # Build canonical stage A or B in local NEU before swap & azimuth rotation
            base_alt_m = 6096.0
            if stage == "A":
                # Rear-quarter pursuit start: ego 1400-2000m behind target tail, low AO & TA
                dist = float(self._rng.uniform(1400.0, 2000.0))
                ao_offset = float(self._rng.uniform(-15.0, 15.0))
                ta_offset = float(self._rng.uniform(-35.0, 35.0))
                alt_bonus = float(self._rng.uniform(0.0, 300.0))

                p1_n, p1_e, p1_u, psi1 = -0.5 * dist, 0.0, base_alt_m + alt_bonus, ao_offset % 360.0
                p2_n, p2_e, p2_u, psi2 = +0.5 * dist, 0.0, base_alt_m, ta_offset % 360.0
            else:
                # Stage B: Medium-range beam/angled turning fight (2400-3600m, 75-115 deg crossing)
                dist = float(self._rng.uniform(2400.0, 3600.0))
                cross_deg = float(self._rng.uniform(75.0, 115.0))
                side = 1.0 if self._rng.random() < 0.5 else -1.0
                p1_n, p1_e, p1_u, psi1 = -0.5 * dist, 0.0, base_alt_m, 0.0
                p2_n, p2_e, p2_u, psi2 = +0.5 * dist, 0.0, base_alt_m, (180.0 - side * cross_deg) % 360.0

            # v2.8 energy asymmetry: ego - enemy altitude difference = dh_m (before swap)
            p1_u += 0.5 * dh_m
            p2_u -= 0.5 * dh_m

            if swap:
                p1_n, p1_e, p1_u, psi1, p2_n, p2_e, p2_u, psi2 = (
                    p2_n, p2_e, p2_u, psi2, p1_n, p1_e, p1_u, psi1
                )

            for st, (nn, ee, uu, ppsi) in zip(
                (ego_state, enm_state),
                [(p1_n, p1_e, p1_u, psi1), (p2_n, p2_e, p2_u, psi2)],
            ):
                rn, re, rpsi = rotate_neu_and_heading(nn, ee, ppsi, rot_deg)
                lon, lat, alt = neu_to_lla(rn, re, uu, ref_lon, ref_lat, ref_alt)
                st["ic_long_gc_deg"] = lon
                st["ic_lat_geod_deg"] = lat
                st["ic_h_sl_ft"] = alt / 0.3048
                st["ic_psi_true_deg"] = rpsi
                st["ic_u_fps"] = 800.0

        self._jsbsims[ego_id].init_state = ego_state
        self._jsbsims[enm_id].init_state = enm_state
        # Telemetry: effective (post-swap) ego - enemy values plus the configured ones
        self.initial_asym = {
            "stage": str(stage),
            "swap": bool(swap),
            "dh_cfg_m": float(dh_m),
            "angle_cfg": int(angle_side),
            "dh_m": -float(dh_m) if swap else float(dh_m),
            "angle_side": -int(angle_side) if swap else int(angle_side),
        }

    def reset_simulators(self):
        if self._eval_override is not None:
            ov = self._eval_override
            self._rng = np.random.default_rng(ov["seed"])
            self._apply_initial_geometry(
                stage=ov["stage"],
                swap=ov["swap"],
                rot_deg=ov["rot_deg"],
                dh_m=float(ov.get("dh_m", 0.0)),
                angle_side=int(ov.get("angle_side", 0)),
            )
        else:
            stage = self._sample_stage()
            sym = bool(getattr(self.config, "symmetric_reset", True))
            swap = bool(self._rng.random() < 0.5) if sym else False
            rot_deg = float(self._rng.uniform(0.0, 360.0)) if sym else 0.0
            dh_m, angle_side = self._sample_asym(stage) if sym else (0.0, 0)
            self._apply_initial_geometry(
                stage=stage, swap=swap, rot_deg=rot_deg, dh_m=dh_m, angle_side=angle_side
            )

        for sim in self._jsbsims.values():
            sim.reload()
        self._tempsims.clear()
