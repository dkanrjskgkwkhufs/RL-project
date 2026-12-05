"""Torque env with a scalable hoop opening and an optional early-touch bonus.

hoop_scale multiplies the rim-plane scoring clearance (1.0 = the real opening).
It only changes the success test, never the physics. Evaluation always uses
BasketballTorqueEnv (scale 1.0), so reported success rates are at the real hoop size.

touch_bonus (default 0 = off): one-time reward when the arm pushes the ball within the first
touch_time seconds. After release only gravity acts on the ball until something touches it, so
a horizontal speed or an upward speed above touch_speed (m/s) means the arm hit it (or carried it
at release). Successful policies release at t=0 and then strike the dropped ball with the arm tip.
Training only; evaluation never uses the bonus.

shoulder_penalty (default 0 = off): during the first shoulder_time seconds, every control step
subtracts shoulder_penalty * max(0, q_shoulder - shoulder_limit) * control_dt. It keeps the
shoulder from swinging forward ("falling over") before the forearm can scoop the dropped ball;
failing policies reach q1 ~ 0 by 0.3 s, successful ones stay near -1.8. Training only.
"""
import numpy as np

from .basketball_torque_env import BasketballTorqueEnv, HoopPassage


class CurriculumTorqueEnv(BasketballTorqueEnv):
    hoop_scale = 1.0
    touch_bonus = 0.0
    touch_time = 0.3
    touch_speed = 0.5
    touched = False
    shoulder_penalty = 0.0
    shoulder_limit = -1.0
    shoulder_time = 0.5

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Scale is fixed for the whole episode; it is read at reset time.
        self.passage = HoopPassage(self.clearance * self.hoop_scale)
        self.touched = False
        info['hoop_scale'] = float(self.hoop_scale)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        bonus = 0.
        if (self.touch_bonus > 0. and self.released and not self.touched
                and self.data.time <= self.touch_time + 1e-9):
            velocity = self._ball_velocity()
            horizontal = float(np.hypot(velocity[0], velocity[1]))
            if horizontal >= self.touch_speed or float(velocity[2]) >= self.touch_speed:
                self.touched = True
                bonus = float(self.touch_bonus)
        penalty = 0.
        if self.shoulder_penalty > 0. and self.data.time <= self.shoulder_time + 1e-9:
            excess = max(0., float(self.data.qpos[self.qadr[0]]) - self.shoulder_limit)
            penalty = self.shoulder_penalty * excess * float(self.dt)
        info['hoop_scale'] = float(self.hoop_scale)
        info['touch_bonus'] = bonus
        info['shoulder_penalty'] = penalty
        return obs, float(reward + bonus - penalty), terminated, truncated, info
