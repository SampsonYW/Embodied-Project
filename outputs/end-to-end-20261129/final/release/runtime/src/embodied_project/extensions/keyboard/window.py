"""Keyboard controls for manual joint targets and demo playback."""

import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES

from embodied_project.sim.inspection import CollisionView
from .demo import DEMOS, demonstration
from .observer import ObserverWindow

RIGHT = ARM_INDEX["right"]


class KeyboardWindow:
    def __init__(self, env, *, stop_requested=None):
        self.stop_requested = stop_requested
        self.env = env
        self.root = tk.Tk()
        self.task_id = env.unwrapped.task_id
        self.arm = RIGHT
        self.dual = "left" in env.unwrapped.robots
        self.root.title(f"SO-101 · {self.task_id.title()}")
        native = env.unwrapped.sim_config.enable_rendering
        self.collision_view = None if native else CollisionView(env.unwrapped)
        self.observer = None
        self.canvas = tk.Label(self.root)
        self.canvas.pack()
        self.status = tk.StringVar(self.root)
        status_label = tk.Label(self.root, textvariable=self.status)
        status_label.pack()
        views = "前视 / 腕部" if native else "斜视 / 俯视"
        keys = f"1–6 选择关节　 ↑ / ↓ 增减 3°　 V {views}　 O 独立观察　 R 重置　 Esc 退出"
        if self.task_id in DEMOS:
            keys += "　 D 演示"
        if self.dual:
            keys += "　 A 切换左右臂"
        keys_label = tk.Label(self.root, text=keys)
        keys_label.pack(pady=6)
        for label in (status_label, keys_label):
            label.configure(wraplength=min(self.root.winfo_screenwidth()-48, self.root.winfo_pixels("9i")))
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
        seed = DEMOS[self.task_id].seed if self.task_id in DEMOS else 0
        self.observation, info = self.env.reset(seed=seed)
        self.metrics = info["task_metrics"]
        self.action = self.observation["joint_position"].copy()
        self.replay = demonstration(self.action, self.task_id) if demo else None
        self.phase = "演示" if demo else "手动 · 等待输入"
        self.steps_left = 0
        self.ended = False
        self.draw()

    def draw(self):
        if self.collision_view is None:
            wrist = "right_wrist" if self.arm == RIGHT else "left_wrist"
            camera = wrist if self.alternate_view else "front"
            frame = Image.fromarray(self.observation["images"][camera])
        else:
            frame = self.collision_view.frame(self.alternate_view)
        self.image = ImageTk.PhotoImage(frame)
        self.canvas.configure(image=self.image)
        if self.observer is not None:
            self.observer.redraw()
        task = self.env.unwrapped.task_config
        degrees = np.rad2deg(self.action[self.arm, self.joint])
        if self.task_id == "lift":
            detail = f"方块底高 {100 * self.metrics['cube_bottom_height_m']:.1f} / {100 * task.lift_clearance_m:g} cm"
        elif self.task_id == "tower":
            stages = {"base": "绿块放入中央格", "stack": "中央格叠红块", "pick": "侧夹底块", "hold": "原地举塔保持"}
            detail = f"{stages[self.metrics['stage']]}　塔底离桌 {100 * self.metrics['clearance_m']:.1f} cm"
        elif self.task_id == "stack":
            detail = f"红叠绿　中心偏差 {100 * self.metrics['center_offset_m']:.1f} cm"
        elif self.task_id == "sort":
            detail = f"红块到位 {int(self.metrics['red_in_target'])}　绿块到位 {int(self.metrics['green_in_target'])}"
        else:
            detail = self.task_id
        arm_name = "右臂" if self.arm == RIGHT else "左臂"
        self.status.set(
            f"{self.phase}　|　{arm_name} {self.joint + 1} {JOINT_NAMES[self.joint]}　目标 {degrees:.0f}°"
            f"　|　{detail}"
            f"　连续 {self.metrics['success_streak']} / {task.success_hold_steps} 步"
        )

    def on_key(self, event):
        key = event.keysym.lower()
        if key == "escape":
            self.close()
        elif key == "o":
            self.toggle_observer()
        elif key == "r" or (key == "d" and self.task_id in DEMOS):
            self.reset(demo=key == "d")
        elif key == "a" and self.dual:
            self.arm = 1 - self.arm
            self.draw()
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
            index = (self.arm, self.joint)
            limits = self.env.action_space
            self.action[index] = np.clip(self.action[index] + delta, limits.low[index], limits.high[index])
            self.steps_left = 5

    def tick(self):
        if self.stop_requested and self.stop_requested():
            self.close()
            return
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
