"""1v1 NoWeapon SingleCombatEnv with symmetric reset & 3-stage initial geometry curriculum."""
import copy
import math
from typing import Optional
import numpy as np

from ..tasks.singlecombat_adv_task import SingleCombatAdvTask
from ..utils.flight_geometry import lla_to_neu, neu_to_lla, rotate_neu_and_heading
from .singlecombat_env import SingleCombatEnv


class SingleCombatAdvEnv(SingleCombatEnv):
    def __init__(self, config_name: str):
        self._training_progress = 0.0
        self._eval_override: Optional[dict] = None
        self._rng = np.random.default_rng(1)
        self._base_init_states = {}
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

    def set_eval_init(self, seed: int, swap: bool, stage: str = "C", rot_deg: float = 0.0):
        self._eval_override = {
            "seed": int(seed),
            "swap": bool(swap),
            "stage": str(stage),
            "rot_deg": float(rot_deg),
        }

    def clear_eval_init(self):
        self._eval_override = None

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

    def _apply_initial_geometry(self, stage: str, swap: bool, rot_deg: float):
        ego_id = self.ego_ids[0]
        enm_id = self.enm_ids[0]
        center = getattr(self.config, "battle_field_center", [120.0, 60.0, 0.0])
        ref_lon, ref_lat, ref_alt = float(center[0]), float(center[1]), float(center[2]) if len(center) > 2 else 0.0

        ego_state = copy.deepcopy(self._base_init_states[ego_id])
        enm_state = copy.deepcopy(self._base_init_states[enm_id])

        if stage == "C":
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

    def reset_simulators(self):
        if self._eval_override is not None:
            ov = self._eval_override
            self._rng = np.random.default_rng(ov["seed"])
            self._apply_initial_geometry(stage=ov["stage"], swap=ov["swap"], rot_deg=ov["rot_deg"])
        else:
            stage = self._sample_stage()
            sym = bool(getattr(self.config, "symmetric_reset", True))
            swap = bool(self._rng.random() < 0.5) if sym else False
            rot_deg = float(self._rng.uniform(0.0, 360.0)) if sym else 0.0
            self._apply_initial_geometry(stage=stage, swap=swap, rot_deg=rot_deg)

        for sim in self._jsbsims.values():
            sim.reload()
        self._tempsims.clear()