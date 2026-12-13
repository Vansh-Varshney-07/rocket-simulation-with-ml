import gymnasium as gym
import numpy as np
from math import sin, cos


class Lander(gym.Env):
    """Dimensionless 2D game. Episodes end at contact or the time limit."""
    def __init__(self, partial=False, hard=False):
        self.partial, self.hard = partial, hard
        self.action_space = gym.spaces.Discrete(6)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (7,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x, self.y, self.v, self.w, self.angle = self.np_random.uniform(
            [-.6, .8, -.12, -.25, -.15], [.6, 1.3, .12, 0, .15])
        if self.hard:
            self.x = self.np_random.choice([-1, 1]) * self.np_random.uniform(.7, 1.)
        self.spin, self.fuel, self.t = 0., 1., 0
        return self.observe(), {}

    def observe(self):
        obs = np.array([self.x, self.y, self.v, self.w, self.angle, self.spin, self.fuel], np.float32)
        if self.partial:
            obs[[2, 3, 5]] = 0
        return obs

    def cost(self):
        return 5*abs(self.x) + 3*abs(self.y) + 2*(abs(self.v)+abs(self.w)) + abs(self.angle)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(action)
        before = self.cost()
        main, side = int(action)%2, (0, -1, 1)[int(action)//2]
        spent = .012*main + .004*abs(side)
        if spent > self.fuel:
            main = side = spent = 0
        self.fuel -= spent
        dt = .04
        self.spin += dt*(side - .6*self.spin)
        self.angle += dt*self.spin
        self.v += dt*(1.5*main*sin(self.angle) + .5*side)
        self.w += dt*(1.5*main*cos(self.angle) - .7)
        self.x += dt*self.v
        self.y += dt*self.w
        self.t += 1
        end = self.y <= 0 or abs(self.x)>2 or self.y>3 or abs(self.angle)>1.5
        timeout = self.t >= 160 and not end
        ok = (self.y <= 0 and abs(self.x)<.22 and abs(self.v)<.25 and
              abs(self.w)<.35 and abs(self.angle)<.25 and abs(self.spin)<.4)
        reward = before-self.cost()-spent + (20 if ok else -10 if end or timeout else 0)
        return self.observe(), float(reward), bool(end), bool(timeout), dict(success=bool(ok))
