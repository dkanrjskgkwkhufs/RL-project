"""Torque env with a scalable hoop opening for training curricula.

hoop_scale multiplies the rim-plane scoring clearance (1.0 = the real opening).
It only changes the success test, never the physics. Evaluation always uses
BasketballTorqueEnv (scale 1.0), so reported success rates are at the real hoop size.

hold_bonus (default 0 = off): during the first hold_time seconds, every control step in which
the ball center is within hold_radius (m) of the arm tip ("hand" site) accumulates hold_bonus.
The accumulated bonus is paid ONCE, on the step where the ball is released. If the ball is
never released, nothing is paid, so never throwing is not rewarded.
Maximum payout = hold_bonus * hold_time / control_dt. Training only; never in evaluation.
"""
import numpy as np

from .basketball_torque_env import BasketballTorqueEnv, HoopPassage


class CurriculumTorqueEnv(BasketballTorqueEnv):
    hoop_scale = 1.0
    hold_bonus = 0.0
    hold_time = 0.0
    hold_radius = 0.12
    pending_hold_bonus = 0.0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Scale is fixed for the whole episode; it is read at reset time.
        self.passage = HoopPassage(self.clearance * self.hoop_scale)
        self.pending_hold_bonus = 0.
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, info

    def step(self, action):
        was_released = self.released
        obs, reward, terminated, truncated, info = super().step(action)
        bonus = 0.
        if self.hold_bonus > 0. and not was_released:
            if self.released:
                bonus = self.pending_hold_bonus  # paid once, at the release step
                self.pending_hold_bonus = 0.
            elif self.data.time <= self.hold_time + 1e-9:
                tip_distance = float(np.linalg.norm(
                    self._ball_position() - self.data.site_xpos[self.hand_id]))
                if tip_distance <= self.hold_radius:
                    self.pending_hold_bonus += float(self.hold_bonus)
        info['hoop_scale'] = float(self.hoop_scale)
        info['hold_bonus'] = bonus
        return obs, float(reward + bonus), terminated, truncated, info
