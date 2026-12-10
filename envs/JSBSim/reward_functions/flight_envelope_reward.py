"""Single-aircraft flight envelope penalties. All calculations use SI units."""
import math

from ..core.catalog import Catalog as c
from .reward_function_base import BaseRewardFunction


def kinetic_deck(speed, climb_rate, base_altitude=2850.0):
    ratio = max(-1.0, min(1.0, climb_rate / max(speed, 1.0)))
    dive_angle = max(0.0, -math.asin(ratio))
    return base_altitude + speed ** 2 * (1.0 - math.cos(dive_angle)) / (9.80665 * math.sqrt(15.0))


def sigmoid(value):
    exp_term = math.exp(-abs(value))
    return (1.0 if value >= 0.0 else exp_term) / (1.0 + exp_term)


class FlightEnvelopeReward(BaseRewardFunction):
    channels = ('ep_r_deck', 'ep_r_speed', 'ep_r_ceil')

    def __init__(self, config):
        super().__init__(config)
        self.mode = getattr(config, 'deck_mode', 'kinetic')
        self.base_altitude = getattr(config, 'deck_base_altitude_m', 2850.0)
        self.alpha = getattr(config, 'alpha', 0.05)
        if self.mode not in ('kinetic', 'lookahead'):
            raise ValueError('deck_mode must be kinetic or lookahead')
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError('alpha must be in (0, 1]')
        self.ema = {}
        self.totals = {}

    def reset(self, task, env):
        self.reward_trajectory.clear()
        self.ema = {uid: sim.get_property_value(c.velocities_vc_mps)
                    for uid, sim in env.agents.items()}
        self.totals = {uid: dict.fromkeys(self.channels, 0.0) for uid in env.agents}

    def get_reward(self, task, env, agent_id):
        sim = env.agents[agent_id]
        altitude, climb_fps, calibrated_speed = sim.get_property_values(
            [c.position_h_sl_m, c.velocities_h_dot_fps, c.velocities_vc_mps])
        climb_rate = climb_fps * 0.3048
        if self.mode == 'kinetic':
            margin = kinetic_deck(math.hypot(*sim.get_velocity()), climb_rate, self.base_altitude) - altitude
        else:
            margin = self.base_altitude - (altitude + 3.0 * climb_rate)
        smooth_speed = self.ema[agent_id] + self.alpha * (calibrated_speed - self.ema[agent_id])
        self.ema[agent_id] = smooth_speed
        deck = -0.15 * sigmoid(margin / 250.0)
        speed = -0.05 * sigmoid((110.0 - smooth_speed) / 10.0)
        ceiling = -0.05 * sigmoid((altitude - 9000.0) / 300.0)
        for channel, value in zip(self.channels, (deck, speed, ceiling)):
            self.totals[agent_id][channel] += value
        return deck + speed + ceiling
