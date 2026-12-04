"""Torque env with a scalable hoop opening for training curricula.

hoop_scale multiplies the rim-plane scoring clearance (1.0 = the real opening).
It only changes the success test, never the physics. Evaluation always uses
BasketballTorqueEnv (scale 1.0), so reported success rates are at the real hoop size.

hold_bonus (default 0 = off): reward added at every control step during the first hold_time
seconds while the ball center is within hold_radius (m) of the arm tip ("hand" site). The ball
starts about 0.08 m from the tip, so a held or carried ball keeps earning it, while a ball
dropped right after release leaves the radius and stops earning it.
Total possible bonus = hold_bonus * hold_time / control_dt. Training only; never in evaluation.
"""
import numpy as np

from .basketball_torque_env import BasketballTorqueEnv, HoopPassage


class CurriculumTorqueEnv(BasketballTorqueEnv):
    hoop_scale = 1.0
    hold_bonus = 0.0
    hold_time = 0.0
    hold_radius = 0.12

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Scale is fixed for the whole episode; it is read at reset time.
        self.passage = HoopPassage(self.clearance * self.hoop_scale)
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        bonus = 0.
        if self.hold_bonus > 0. and self.data.time <= self.hold_time + 1e-9:
            tip_distance = float(np.linalg.norm(self._ball_position() - self.data.site_xpos[self.hand_id]))
            if tip_distance <= self.hold_radius:
                bonus = float(self.hold_bonus)
        info['hoop_scale'] = float(self.hoop_scale)
        info['hold_bonus'] = bonus
        return obs, float(reward + bonus), terminated, truncated, info
