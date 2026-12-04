"""Torque env with a scalable hoop opening for training curricula.

hoop_scale multiplies the rim-plane scoring clearance (1.0 = the real opening).
It only changes the success test, never the physics. Evaluation always uses
BasketballTorqueEnv (scale 1.0), so reported success rates are at the real hoop size.

hold_bonus (default 0 = off): reward added at every control step while the ball is still
held by the arm tip (not released) and sim time <= hold_time. It discourages dropping
the ball before the arm moves. Total possible bonus = hold_bonus * hold_time / control_dt.
Training only; evaluation never uses it.
"""
from .basketball_torque_env import BasketballTorqueEnv, HoopPassage


class CurriculumTorqueEnv(BasketballTorqueEnv):
    hoop_scale = 1.0
    hold_bonus = 0.0
    hold_time = 0.0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Scale is fixed for the whole episode; it is read at reset time.
        self.passage = HoopPassage(self.clearance * self.hoop_scale)
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        bonus = 0.
        if self.hold_bonus > 0. and not self.released and self.data.time <= self.hold_time + 1e-9:
            bonus = float(self.hold_bonus)
        info['hoop_scale'] = float(self.hoop_scale)
        info['hold_bonus'] = bonus
        return obs, float(reward + bonus), terminated, truncated, info
