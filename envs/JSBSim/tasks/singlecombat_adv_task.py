"""1v1 NoWeapon SingleCombat Task with v2.1 7-channel reward & A+B telemetry."""
import math
from typing import Dict, Tuple
import numpy as np
from gymnasium import spaces

from ..core.catalog import Catalog as c
from ..reward_functions.combat_adv_reward import CombatAdvReward
from .singlecombat_task import SingleCombatTask


class SingleCombatAdvTask(SingleCombatTask):
    def __init__(self, config):
        self.use_energy_obs = bool(getattr(config, "use_energy_obs", True))
        self.advantage_eps = float(getattr(config, "advantage_eps", 395.8411268394256))
        self.altitude_limit = float(getattr(config, "altitude_limit", 2500.0))
        # Mid-range tail-tracking band for the tail_tracking_ratio telemetry metric.
        # Deliberately decoupled from the close-range cone bonus (150-1000 m) inside
        # CombatAdvReward: that one stays untouched.
        self.track_ao_max_deg = float(getattr(config, "track_ao_max_deg", 30.0))
        self.track_ta_max_deg = float(getattr(config, "track_ta_max_deg", 60.0))
        self.track_dist_min_m = float(getattr(config, "track_dist_min_m", 300.0))
        self.track_dist_max_m = float(getattr(config, "track_dist_max_m", 3000.0))
        super().__init__(config)
        # Replace the inherited Altitude/Posture/EventDriven stack with the v2.1 set
        self.load_reward_function()

    def load_observation_space(self):
        super().load_observation_space()
        # Keep the 15-dim legacy box: the inherited get_obs() clips against
        # self.observation_space, which must stay 15-dim during that call.
        self._obs_space_legacy = self.observation_space
        if self.use_energy_obs:
            self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(17,), dtype=np.float32)

    def load_reward_function(self):
        self.combat_reward = CombatAdvReward(self.config)
        self.reward_functions = [self.combat_reward]

    def reset(self, env):
        super().reset(env)
        self.ego_id = env.ego_ids[0]
        self.enm_id = env.enm_ids[0]
        self._ep_steps = 0
        self._episode_terminated = False
        self._min_vc_mps: Dict[str, float] = {}
        self._low_cas_streak: Dict[str, int] = {}
        self._low_cas_max_streak: Dict[str, int] = {}
        self._low_cas_steps: Dict[str, int] = {}
        self._cone_steps: Dict[str, int] = {}
        self._track_steps: Dict[str, int] = {}
        self._cum_s_geom: Dict[str, float] = {}
        self._ata_sum: Dict[str, float] = {}
        self._delta_es_sum: Dict[str, float] = {}

        for uid, sim in env.agents.items():
            vc_mps = float(sim.get_property_value(c.velocities_vc_fps)) * 0.3048
            self._min_vc_mps[uid] = vc_mps
            self._low_cas_streak[uid] = 0
            self._low_cas_max_streak[uid] = 0
            self._low_cas_steps[uid] = 0
            self._cone_steps[uid] = 0
            self._track_steps[uid] = 0
            self._cum_s_geom[uid] = 0.0
            self._ata_sum[uid] = 0.0
            self._delta_es_sum[uid] = 0.0

    def get_obs(self, env, agent_id):
        if not self.use_energy_obs:
            return super().get_obs(env, agent_id)

        full_space = self.observation_space
        self.observation_space = self._obs_space_legacy
        try:
            base_obs = super().get_obs(env, agent_id)
        finally:
            self.observation_space = full_space

        if hasattr(self, "combat_reward") and agent_id in self.combat_reward.last_geom:
            geom = self.combat_reward.last_geom[agent_id]
            ema_vc = self.combat_reward.ema_vc.get(
                agent_id, float(env.agents[agent_id].get_property_value(c.velocities_vc_fps)) * 0.3048
            )
        else:
            geom = self.combat_reward._compute_agent_geom(env, agent_id)
            ema_vc = float(env.agents[agent_id].get_property_value(c.velocities_vc_fps)) * 0.3048

        extra = np.array(
            [
                np.clip(geom["delta_es_m"] / 2000.0, -5.0, 5.0),
                np.clip(ema_vc / 340.0, 0.0, 5.0),
            ],
            dtype=np.float32,
        )
        return np.concatenate([np.asarray(base_obs, dtype=np.float32), extra], axis=0)

    def step(self, env):
        super().step(env)
        self._ep_steps += 1
        for uid, sim in env.agents.items():
            vc_mps = float(sim.get_property_value(c.velocities_vc_fps)) * 0.3048
            self._min_vc_mps[uid] = min(self._min_vc_mps[uid], vc_mps)
            # v2.8 route B stall metric: sustained calibrated-airspeed floor (<110 m/s)
            if vc_mps < 110.0:
                self._low_cas_streak[uid] += 1
                self._low_cas_steps[uid] += 1
                if self._low_cas_streak[uid] > self._low_cas_max_streak[uid]:
                    self._low_cas_max_streak[uid] = self._low_cas_streak[uid]
            else:
                self._low_cas_streak[uid] = 0

    def get_reward(self, env, agent_id, info={}):
        reward, info = super().get_reward(env, agent_id, info)
        geom = self.combat_reward.last_geom[agent_id]
        self._cone_steps[agent_id] += int(geom["in_tail_cone"] > 0.5)
        self._track_steps[agent_id] += int(
            geom["ao_deg"] < self.track_ao_max_deg
            and geom["ta_deg"] < self.track_ta_max_deg
            and self.track_dist_min_m <= geom["distance_m"] <= self.track_dist_max_m
        )
        self._cum_s_geom[agent_id] += float(geom["s_geom"])
        self._ata_sum[agent_id] += float(geom["ao_deg"])
        self._delta_es_sum[agent_id] += float(geom["delta_es_m"])

        if agent_id == self.ego_id:
            vc_mps = float(env.agents[agent_id].get_property_value(c.velocities_vc_fps)) * 0.3048
            info["vc_mps"] = vc_mps
            info["ata_deg"] = float(geom["ao_deg"])
            info["ta_deg"] = float(geom["ta_deg"])
            info["distance_m"] = float(geom["distance_m"])
            info["in_wez"] = bool(geom["in_tail_cone"] > 0.5)
            info["delta_es_m"] = float(geom["delta_es_m"])

        # BaseEnv.step() calls get_termination() BEFORE get_reward(), so the channel
        # snapshot taken there misses the terminal +/-40 event term. Re-snapshot once
        # the terminal reward of this step has been accumulated into totals.
        if (
            self._episode_terminated
            and agent_id == self.ego_id
            and bool(getattr(self.config, "log_reward_channels", True))
        ):
            info["log_reward_channels"] = True
            for ch, val in self.combat_reward.totals[self.ego_id].items():
                info[ch] = float(val)
        return reward, info

    def _diagnose_crash(self, sim) -> Tuple[bool, str]:
        alt_m = float(sim.get_property_value(c.position_h_sl_m))
        if alt_m < self.altitude_limit:
            return True, "LowAltitude"
        if bool(sim.is_crash):
            return True, "CrashOrExtremeState"
        if bool(sim.is_shotdown):
            return True, "Shotdown"
        return False, "none"

    def get_termination(self, env, agent_id, info={}):
        done, info = super().get_termination(env, agent_id, info)

        ego_sim = env.agents[self.ego_id]
        enm_sim = env.agents[self.enm_id]
        ego_crashed, ego_reason = self._diagnose_crash(ego_sim)
        enemy_crashed, _ = self._diagnose_crash(enm_sim)
        timeout = bool(env.current_step >= env.max_steps)

        if ego_crashed or enemy_crashed or timeout:
            done = True

        if done and agent_id == self.ego_id:
            steps = max(1, int(env.current_step))
            wez_ratio = float(self._cone_steps[self.ego_id]) / float(steps)
            tail_ratio = float(self._track_steps[self.ego_id]) / float(steps)
            delta_s = float(self._cum_s_geom[self.ego_id])
            self._episode_terminated = True

            if ego_crashed:
                adv_win = 0
                adv_draw = 0
                done_reason = ego_reason
            elif enemy_crashed:
                adv_win = 1
                adv_draw = 0
                done_reason = "opponent_crashed"
            else:
                done_reason = "timeout"
                if delta_s > self.advantage_eps:
                    adv_win = 1
                    adv_draw = 0
                elif delta_s < -self.advantage_eps:
                    adv_win = 0
                    adv_draw = 0
                else:
                    adv_win = 0
                    adv_draw = 1

            info["episode_steps"] = steps
            info["ego_crashed"] = ego_crashed
            info["enemy_crashed"] = enemy_crashed
            info["ego_alive"] = not ego_crashed
            info["enemy_alive"] = not enemy_crashed
            info["crash_reason"] = ego_reason if ego_crashed else "none"
            info["done_reason"] = done_reason
            info["min_airspeed_mps"] = float(self._min_vc_mps[self.ego_id])
            info["low_cas_max_streak"] = int(self._low_cas_max_streak[self.ego_id])
            info["low_cas_steps"] = int(self._low_cas_steps[self.ego_id])
            info["wez_ratio"] = wez_ratio
            info["tail_tracking_ratio"] = tail_ratio
            info["mean_ata_deg"] = float(self._ata_sum[self.ego_id]) / float(steps)
            info["mean_delta_es_m"] = float(self._delta_es_sum[self.ego_id]) / float(steps)
            info["delta_s_geom"] = delta_s
            info["advantage_win"] = adv_win
            info["advantage_draw"] = adv_draw
            asym = getattr(env, "initial_asym", None) or {}
            info["init_dh_m"] = float(asym.get("dh_m", 0.0))
            info["init_angle_side"] = int(asym.get("angle_side", 0))

            if bool(getattr(self.config, "log_reward_channels", True)):
                info["log_reward_channels"] = True
                for ch, val in self.combat_reward.totals[self.ego_id].items():
                    info[ch] = float(val)

        return done, info
