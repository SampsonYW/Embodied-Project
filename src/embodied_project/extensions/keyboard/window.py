"""Keyboard controls for manual joint targets and demo playback."""

import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from embodied_project.sim.constants import JOINT_NAMES

from .collision_view import CollisionView
from .demo import DEMO_SEED, RIGHT, demonstration
from .observer import ObserverWindow


class LiftWindow:
    def __init__(self, env):
        self.env = env
        self.root = tk.Tk()
        self.root.title("SO-101 · Lift")
        native = env.unwrapped.sim_config.enable_rendering
        self.collision_view = None if native else CollisionView(env.unwrapped)
        self.observer = None
        self.canvas = tk.Label(self.root)
        self.canvas.pack()
        self.status = tk.StringVar(self.root)
        tk.Label(self.root, textvariable=self.status).pack()
        views = "前视 / 腕部" if native else "斜视 / 俯视"
        keys = f"1–6 选择关节　 ↑ / ↓ 增减 3°　 V {views}　 O 独立观察　 R 重置　 D 演示　 Esc 退出"
        tk.Label(self.root, text=keys).pack(pady=6)
        self.joint = 0
        self.alternate_view = False
        self.reset()

    def run(self):
        self.root.bind("<KeyPress>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = self.root.after(0, self.tick)
        self.root.mainloop()

    def close(self):
        self.root.after_cancel(self.timer)
        self.root.destroy()

    def toggle_observer(self):
        if self.observer is None:
            view = self.collision_view or CollisionView(self.env.unwrapped)
            self.observer = ObserverWindow(self.root, view, self.on_key, self.toggle_observer)
        else:
            self.observer.destroy()
            self.observer = None

    def reset(self, demo=False):
        self.observation, info = self.env.reset(seed=DEMO_SEED)
        self.metrics = info["task_metrics"]
        self.action = self.observation["joint_position"].copy()
        self.replay = demonstration(self.action) if demo else None
        self.phase = "演示" if demo else "手动 · 等待输入"
        self.steps_left = 0
        self.ended = False
        self.draw()

    def draw(self):
        if self.collision_view is None:
            camera = "right_wrist" if self.alternate_view else "front"
            frame = Image.fromarray(self.observation["images"][camera])
        else:
            frame = self.collision_view.frame(self.alternate_view)
        self.image = ImageTk.PhotoImage(frame)
        self.canvas.configure(image=self.image)
        if self.observer is not None:
            self.observer.redraw()
        task = self.env.unwrapped.task_config
        degrees = np.rad2deg(self.action[RIGHT, self.joint])
        height_cm = 100 * self.metrics["cube_bottom_height_m"]
        self.status.set(
            f"{self.phase}　|　{self.joint + 1} {JOINT_NAMES[self.joint]}　目标 {degrees:.0f}°"
            f"　|　方块底高 {height_cm:.1f} / {100 * task.lift_clearance_m:g} cm"
            f"　连续 {self.metrics['success_streak']} / {task.success_hold_steps} 步"
        )

    def on_key(self, event):
        key = event.keysym.lower()
        if key == "escape":
            self.close()
        elif key == "o":
            self.toggle_observer()
        elif key in ("r", "d"):
            self.reset(demo=key == "d")
        elif key == "v":
            self.alternate_view = not self.alternate_view
            self.draw()
        elif key in ("1", "2", "3", "4", "5", "6"):
            self.joint = int(key) - 1
            self.draw()
        elif key in ("up", "down") and not self.ended:
            self.replay = None
            self.phase = "手动"
            delta = np.deg2rad(3 if key == "up" else -3)
            index = (RIGHT, self.joint)
            limits = self.env.action_space
            self.action[index] = np.clip(self.action[index] + delta, limits.low[index], limits.high[index])
            self.steps_left = 5

    def tick(self):
        start = time.monotonic()
        if self.replay is not None:
            item = next(self.replay, None)
            if item is None:
                self.replay = None
                self.phase = "演示结束"
                self.draw()
            else:
                self.phase, self.action = item
                self.steps_left = 1
        if self.steps_left:
            self.observation, _, success, timeout, info = self.env.step(self.action)
            self.steps_left -= 1
            self.metrics = info["task_metrics"]
            self.ended = success or timeout
            if self.ended:
                self.phase = "成功" if success else "回合超时"
                self.steps_left = 0
                self.replay = None
            self.draw()
        interval = self.env.unwrapped.sim_config.control_dt_s
        delay = interval - (time.monotonic() - start)
        self.timer = self.root.after(max(1, round(1000 * delay)), self.tick)
