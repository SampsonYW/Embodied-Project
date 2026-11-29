"""Read-only orbit view for the tabletop keyboard extension."""

import tkinter as tk

from PIL import ImageTk


class ObserverWindow(tk.Toplevel):
    def __init__(self, parent, view, on_key, on_close):
        super().__init__(parent)
        self.title("SO-101 · 独立观察")
        self.view = view
        self.azimuth = 72.0
        self.elevation = 16.0
        self.zoom = 1.0
        self.label = tk.Label(self)
        self.label.pack()
        tk.Label(self, text="左键拖动旋转　滚轮缩放　O 关闭观察窗").pack(pady=4)
        self.label.bind("<ButtonPress-1>", self.start_drag)
        self.label.bind("<B1-Motion>", self.drag)
        self.label.bind("<MouseWheel>", self.scroll)
        self.bind("<KeyPress>", on_key)
        self.protocol("WM_DELETE_WINDOW", on_close)
        self.redraw()
        self.update_idletasks()
        right = parent.winfo_rootx() + parent.winfo_width() + 12
        left = parent.winfo_rootx() - self.winfo_reqwidth() - 12
        if 0 <= right <= parent.winfo_screenwidth() - self.winfo_reqwidth():
            self.geometry(f"+{right}+{max(0, parent.winfo_y())}")
        elif left >= 0:
            self.geometry(f"+{left}+{max(0, parent.winfo_y())}")

    def start_drag(self, event):
        self.anchor = (event.x, event.y)

    def drag(self, event):
        x, y = self.anchor
        self.azimuth = (self.azimuth - 0.45 * (event.x - x)) % 360
        self.elevation = min(89, max(0, self.elevation + 0.4 * (event.y - y)))
        self.anchor = (event.x, event.y)
        self.redraw()

    def scroll(self, event):
        self.zoom = min(3.0, max(0.4, self.zoom * 1.15 ** (event.delta / 120)))
        self.redraw()

    def redraw(self):
        frame = self.view.orbit_frame(self.azimuth, self.elevation, self.zoom)
        self.image = ImageTk.PhotoImage(frame, master=self)
        self.label.configure(image=self.image)
