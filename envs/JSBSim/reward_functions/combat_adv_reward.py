"""v2.4 Ten-Channel Air Combat Maneuvering & Envelope Reward."""
import math
from typing import Dict

from ..core.catalog import Catalog as c
from ..utils.flight_geometry import compute_relative_geometry, lla_to_neu
from .flight_envelope_reward import kinetic_deck, sigmoid
from .reward_function_base import BaseRewardFunction


class CombatAdvReward(BaseRewardFunction):
    """
    Ten-channel v2.4 reward:
      1. ep_r_event     : terminal self-crash (-40.0) / opponent-crash (+40.0), once per episode
      2. ep_r_ramp      : soft TA-gated (150-180 deg zero-grad) linear AO ramp (0.12)
      3. ep_r_align     : TA-independent nose-on-target guidance (0.04 * cos(AO) * dist_weight)
      4. ep_r_adv       : dense relative-aspect advantage gain, positive part only
                          (0.08 * max(0, (cos(AO_ego) - cos(AO_opp)) * dist_weight)),
                          gated to h <= ceiling and CAS >= speed floor. Pays nothing when both
                          aircraft point equally well, so a parallel outer-circle trail scores 0.
      5. ep_r_cone_hold : smooth Gaussian hold inside the 300-3000 m tail corridor (0.12)
      6. ep_r_cone_pbrs : potential-based cone shaping (0.01 * (gamma * Phi' - Phi))
      7. ep_r_energy    : positive-only specific energy advantage, gated to h <= ceiling and
                          CAS >= speed floor (0.005 * max(0, tanh(dEs/2000)))
      8. ep_r_deck      : kinetic hard-deck penalty (-0.15)
      9. ep_r_speed     : EMA calibrated airspeed stall gate (-0.15)
     10. ep_r_ceil      : high-altitude ceiling penalty (-0.12)
    """

    channels = (
        "ep_r_event",
        "ep_r_ramp",
        "ep_r_align",
        "ep_r_adv",
        "ep_r_cone_hold",
        "ep_r_cone_pbrs",
        "ep_r_energy",
        "ep_r_deck",
        "ep_r_speed",
        "ep_r_ceil",
    )

    def __init__(self, config):
        super().__init__(config)
        self.crash_penalty = float(getattr(config, "crash_penalty", -40.0))
        self.win_reward = float(getattr(config, "win_reward", 40.0))

        self.w_ramp = float(getattr(config, "w_ramp", 0.06))
        self.w_align = float(getattr(config, "w_align", 0.02))
        self.w_adv = float(getattr(config, "w_adv", 0.08))
        self.ta_gate_max_deg = float(getattr(config, "ta_gate_max_deg", 150.0))
        self.ta_gate_full_deg = float(getattr(config, "ta_gate_full_deg", 60.0))

        self.w_cone_hold = float(getattr(config, "w_cone_hold", 0.12))
        self.w_cone_pbrs = float(getattr(config, "w_cone_pbrs", 0.01))
        self.pbrs_gamma = float(getattr(config, "pbrs_gamma", 0.99))

        # Hold corridor, aligned with the tail_tracking telemetry band so that the
        # Stage A spawn range (1400-2000 m) already carries a usable gradient.
        self.hold_ao_max_deg = float(getattr(config, "hold_ao_max_deg", 30.0))
        self.hold_ta_max_deg = float(getattr(config, "hold_ta_max_deg", 60.0))
        self.hold_dist_min_m = float(getattr(config, "hold_dist_min_m", 300.0))
        self.hold_dist_max_m = float(getattr(config, "hold_dist_max_m", 3000.0))
        self.hold_dist_center_m = float(getattr(config, "hold_dist_center_m", 1200.0))
        self.hold_dist_sigma_m = float(getattr(config, "hold_dist_sigma_m", 700.0))
        self.hold_ao_scale = float(getattr(config, "hold_ao_scale", 3.0))
        self.hold_ta_scale = float(getattr(config, "hold_ta_scale", 1.5))

        self.w_energy = float(getattr(config, "w_energy", 0.005))
        self.energy_scale_m = float(getattr(config, "energy_scale_m", 2000.0))

        self.deck_mode = getattr(config, "deck_mode", "kinetic")
        self.deck_base_altitude = float(getattr(config, "deck_base_altitude_m", 2850.0))
        self.alpha = float(getattr(config, "alpha", 0.05))
        self.speed_thresh_mps = float(getattr(config, "speed_thresh_mps", 110.0))
        self.ceil_altitude_m = float(getattr(config, "ceil_altitude_m", 9000.0))
        # Envelope weights, aligned with the hard-deck magnitude so that bleeding
        # airspeed to zero is no longer cheaper than busting the deck.
        self.w_deck = float(getattr(config, "w_deck", 0.15))
        self.w_speed = float(getattr(config, "w_speed", 0.15))
        self.w_ceil = float(getattr(config, "w_ceil", 0.12))

        center = getattr(config, "battle_field_center", [120.0, 60.0, 0.0])
        self.ref_lon = float(center[0])
        self.ref_lat = float(center[1])
        self.ref_alt = float(center[2]) if len(center) > 2 else 0.0

        self.ema_vc: Dict[str, float] = {}
        self.prev_phi: Dict[str, float] = {}
        self.totals: Dict[str, Dict[str, float]] = {}
        self.last_geom: Dict[str, Dict[str, float]] = {}
        self._event_awarded: Dict[str, bool] = {}

    def _opponent_id(self, env, agent_id: str) -> str:
        for uid in env.agents.keys():
            if uid != agent_id:
                return uid
        raise ValueError(f"Expected 2 agents in 1v1 env, found: {list(env.agents.keys())}")

    def _compute_agent_geom(self, env, agent_id: str) -> Dict[str, float]:
        opp_id = self._opponent_id(env, agent_id)
        ego_sim = env.agents[agent_id]
        opp_sim = env.agents[opp_id]

        e_lon, e_lat, e_alt, e_vn, e_ve, e_vd = ego_sim.get_property_values([
            c.position_long_gc_deg,
            c.position_lat_geod_deg,
            c.position_h_sl_m,
            c.velocities_v_north_mps,
            c.velocities_v_east_mps,
            c.velocities_v_down_mps,
        ])
        o_lon, o_lat, o_alt, o_vn, o_ve, o_vd = opp_sim.get_property_values([
            c.position_long_gc_deg,
            c.position_lat_geod_deg,
            c.position_h_sl_m,
            c.velocities_v_north_mps,
            c.velocities_v_east_mps,
            c.velocities_v_down_mps,
        ])

        ego_pos = lla_to_neu(e_lon, e_lat, e_alt, self.ref_lon, self.ref_lat, self.ref_alt)
        opp_pos = lla_to_neu(o_lon, o_lat, o_alt, self.ref_lon, self.ref_lat, self.ref_alt)
        ego_vel = [e_vn, e_ve, -e_vd]
        opp_vel = [o_vn, o_ve, -o_vd]
        return compute_relative_geometry(ego_pos, ego_vel, opp_pos, opp_vel)

    def _ta_gate(self, ta_deg: float) -> float:
        if ta_deg >= self.ta_gate_max_deg:
            return 0.0
        span = max(1e-6, self.ta_gate_max_deg - self.ta_gate_full_deg)
        return max(0.0, min(1.0, (self.ta_gate_max_deg - ta_deg) / span))

    def _cone_potential(self, geom: Dict[str, float]) -> float:
        ta_gate = self._ta_gate(geom["ta_deg"])
        if ta_gate <= 0.0:
            return 0.0
        ao_term = math.exp(-geom["ao_deg"] / 30.0)
        ta_term = math.exp(-max(0.0, geom["ta_deg"] - 60.0) / 45.0)
        dist_term = math.exp(-abs(geom["distance_m"] - 600.0) / 1000.0)
        return ta_gate * ao_term * ta_term * dist_term

    def _hold_phi(self, geom: Dict[str, float]) -> float:
        """Smooth 0..1 hold kernel inside the 300-3000 m tail corridor."""
        if not (
            self.hold_dist_min_m <= geom["distance_m"] <= self.hold_dist_max_m
            and geom["ao_deg"] < self.hold_ao_max_deg
            and geom["ta_deg"] < self.hold_ta_max_deg
        ):
            return 0.0
        dist_term = math.exp(
            -((geom["distance_m"] - self.hold_dist_center_m) ** 2)
            / (2.0 * self.hold_dist_sigma_m ** 2)
        )
        ao_term = math.cos(math.radians(geom["ao_deg"] * self.hold_ao_scale))
        ta_term = math.cos(math.radians(geom["ta_deg"] * self.hold_ta_scale))
        return dist_term * ao_term * ta_term

    def reset(self, task, env):
        self.reward_trajectory.clear()
        self.ema_vc = {}
        self.prev_phi = {}
        self.totals = {}
        self.last_geom = {}
        self._event_awarded = {}
        for uid, sim in env.agents.items():
            vc_mps = float(sim.get_property_value(c.velocities_vc_fps)) * 0.3048
            self.ema_vc[uid] = vc_mps
            geom = self._compute_agent_geom(env, uid)
            self.last_geom[uid] = geom
            self.prev_phi[uid] = self._cone_potential(geom)
            self.totals[uid] = dict.fromkeys(self.channels, 0.0)
            self._event_awarded[uid] = False

    def get_reward(self, task, env, agent_id):
        sim = env.agents[agent_id]
        opp_id = self._opponent_id(env, agent_id)
        opp_sim = env.agents[opp_id]

        altitude, climb_fps, vc_fps = sim.get_property_values([
            c.position_h_sl_m,
            c.velocities_h_dot_fps,
            c.velocities_vc_fps,
        ])
        climb_rate = float(climb_fps) * 0.3048
        vc_mps = float(vc_fps) * 0.3048

        smooth_speed = self.ema_vc[agent_id] + self.alpha * (vc_mps - self.ema_vc[agent_id])
        self.ema_vc[agent_id] = smooth_speed

        geom = self._compute_agent_geom(env, agent_id)
        self.last_geom[agent_id] = geom

        # 1. Terminal event (-40 self crash / +40 opponent crash), at most once per episode
        ego_crashed = bool(sim.is_crash or sim.is_shotdown or float(altitude) < float(getattr(task, "altitude_limit", 2500.0)))
        opp_alt = float(opp_sim.get_property_value(c.position_h_sl_m))
        opp_crashed = bool(opp_sim.is_crash or opp_sim.is_shotdown or opp_alt < float(getattr(task, "altitude_limit", 2500.0)))

        if self._event_awarded.get(agent_id, False):
            r_event = 0.0
        elif ego_crashed:
            r_event = self.crash_penalty
        elif opp_crashed:
            r_event = self.win_reward
        else:
            r_event = 0.0
        if r_event != 0.0:
            self._event_awarded[agent_id] = True

        dist_weight = math.exp(-max(0.0, geom["distance_m"] - 1000.0) / 3000.0)

        # 2. Soft TA-gated linear AO ramp (zero-gradient deadzone in [150, 180] deg)
        ta_gate = self._ta_gate(geom["ta_deg"])
        ao_ramp = max(0.0, min(1.0, 1.0 - geom["ao_deg"] / 180.0))
        r_ramp = self.w_ramp * ta_gate * ao_ramp * dist_weight

        # 3. Nose-on-target guidance, deliberately NOT gated by TA: keeps a usable
        # gradient in the head-on / long-range phase where ta_gate is identically zero.
        r_align = self.w_align * max(0.0, math.cos(math.radians(geom["ao_deg"]))) * dist_weight

        # 4. Dense relative-aspect advantage gain. Zero when both aircraft point equally
        # well at each other (the outer-circle parallel trail case); positive only when the
        # ego presses in and turns the opponent, which is what feeds delta_s_geom past eps.
        geom_opp = self._compute_agent_geom(env, opp_id)
        delta_ang = (
            math.cos(math.radians(geom["ao_deg"])) - math.cos(math.radians(geom_opp["ao_deg"]))
        ) * dist_weight
        if float(altitude) <= self.ceil_altitude_m and smooth_speed >= self.speed_thresh_mps:
            r_adv = self.w_adv * max(0.0, float(delta_ang))
        else:
            r_adv = 0.0

        # 5 & 6. Cone hold (0.05) + potential-based shaping (0.01)
        phi_curr = self._cone_potential(geom)
        phi_prev = self.prev_phi[agent_id]
        self.prev_phi[agent_id] = phi_curr
        r_cone_hold = self.w_cone_hold * self._hold_phi(geom)
        r_cone_pbrs = self.w_cone_pbrs * (self.pbrs_gamma * phi_curr - phi_prev)

        # 7. Positive-only specific energy advantage, gated to the valid envelope:
        # above the ceiling or below the calibrated-speed floor it must not pay out.
        if float(altitude) <= self.ceil_altitude_m and smooth_speed >= self.speed_thresh_mps:
            r_energy = self.w_energy * max(0.0, math.tanh(geom["delta_es_m"] / self.energy_scale_m))
        else:
            r_energy = 0.0

        # 8, 9, 10. Flight envelope gates (deck, EMA speed, ceiling)
        if self.deck_mode == "kinetic":
            deck_floor = kinetic_deck(geom["ego_speed_mps"], climb_rate, self.deck_base_altitude)
            margin = deck_floor - float(altitude)
        else:
            margin = self.deck_base_altitude - (float(altitude) + 3.0 * climb_rate)
        r_deck = -self.w_deck * sigmoid(margin / 250.0)
        r_speed = -self.w_speed * sigmoid((self.speed_thresh_mps - smooth_speed) / 10.0)
        r_ceil = -self.w_ceil * sigmoid((float(altitude) - self.ceil_altitude_m) / 300.0)

        step_terms = (
            r_event,
            r_ramp,
            r_align,
            r_adv,
            r_cone_hold,
            r_cone_pbrs,
            r_energy,
            r_deck,
            r_speed,
            r_ceil,
        )
        for ch, val in zip(self.channels, step_terms):
            self.totals[agent_id][ch] += val

        return float(sum(step_terms))
