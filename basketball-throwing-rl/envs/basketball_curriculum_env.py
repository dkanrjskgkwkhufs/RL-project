"""Torque env with a scalable hoop opening for training curricula.

hoop_scale multiplies the rim-plane scoring clearance (1.0 = the real opening).
It only changes the success test, never the physics. Evaluation always uses
BasketballTorqueEnv (scale 1.0), so reported success rates are at the real hoop size.
"""
from .basketball_torque_env import BasketballTorqueEnv, HoopPassage


class CurriculumTorqueEnv(BasketballTorqueEnv):
    hoop_scale = 1.0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Scale is fixed for the whole episode; it is read at reset time.
        self.passage = HoopPassage(self.clearance * self.hoop_scale)
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, reward, terminated, truncated, info
