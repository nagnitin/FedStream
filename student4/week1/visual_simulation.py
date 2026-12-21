"""FedStream desktop demo. Keep this beside battery_model.py and run with Python 3."""
import csv
import random
import tkinter as tk
from tkinter import filedialog, ttk
from copy import deepcopy
from battery_model import PhoneBattery

N = 20
COLORS = ("#6757ca", "#007e72")
NAMES = ("Random", "Battery-aware")
INK, MUTED, BG = "#142c43", "#53687a", "#eef3f7"


class Simulation:
    def __init__(self):
        self.rng = random.Random(42)
        phones = [PhoneBattery(i+1, self.rng.randint(10, 95), self.rng.random() < .25,
                               self.rng.choice([.2, .3, .4, .5]), 1., .05) for i in range(N)]
        self.groups = [phones, deepcopy(phones)]
        self.round = 0
        self.stats = [[0, 0], [0, 0]]
        self.status = [["ready"]*N for _ in NAMES]
        self.rows = []
        self.history = [[[p.battery_level] for p in group] for group in self.groups]

    def toggle(self, i):
        for group in self.groups:
            group[i].is_charging = not group[i].is_charging

    def step(self):
        self.round += 1
        order = self.rng.sample(range(N), N)
        for k, group in enumerate(self.groups):
            selected = {i for i in order if k == 0 or group[i].is_charging
                        or group[i].battery_level > 40}
            chosen = [i for i in order if i in selected][:5]
            for i, p in enumerate(group):
                before = p.battery_level
                status = p.advance_round(i in chosen)
                self.status[k][i] = status
                self.stats[k][0] += status == "trained"
                self.stats[k][1] += status == "dropout"
                self.history[k][i].append(p.battery_level)
                self.rows.append((self.round, NAMES[k], i+1, p.is_charging, before,
                                  p.drain_per_round, status, p.battery_level))


class Display:
    def __init__(self, root):
        self.root = root
        root.title("FedStream  /  Battery simulation")
        root.geometry("1120x730")
        root.minsize(850, 580)
        root.configure(bg=BG)
        self.timer = None
        self.sim = Simulation()
        self.focus = 7
        bar = tk.Frame(root, bg=INK, padx=18, pady=12)
        bar.pack(fill="x")
        tk.Label(bar, text="FedStream   /   Battery lab", bg=INK, fg="white",
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        for label, fn in [("Export CSV", self.export), ("Reset", self.reset),
                          ("Step", self.step), ("Play", self.play)]:
            btn = ttk.Button(bar, text=label, command=fn)
            btn.pack(side="right", padx=3)
            if label == "Play":
                self.play_btn = btn
        self.speed = ttk.Combobox(bar, values=["1x", "5x", "20x"], state="readonly", width=5)
        self.speed.current(1)
        self.speed.pack(side="right", padx=8)
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.c.bind("<Configure>", self.draw)
        self.c.bind("<Button-1>", self.click)
        self.boxes = []

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.play_btn.configure(text="Play")

    def reset(self):
        self.stop()
        self.sim = Simulation()
        self.draw()

    def play(self):
        if self.timer is not None:
            self.stop()
        else:
            self.play_btn.configure(text="Pause")
            self.tick()

    def tick(self):
        self.timer = None
        self.sim.step()
        self.draw()
        if self.sim.round >= 1000:
            self.stop()
        else:
            self.timer = self.root.after(1000 // int(self.speed.get()[:-1]), self.tick)

    def step(self):
        self.stop()
        self.sim.step()
        self.draw()

    def export(self):
        self.stop()
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="fedstream_rounds.csv",
                                           filetypes=[("CSV", "*.csv")])
        if path:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(("round", "policy", "phone_id", "charging", "before_pct",
                            "training_cost_pp_if_selected", "status", "after_pct"))
                w.writerows(self.sim.rows)

    def click(self, event):
        for i, (x, y, right, bottom) in enumerate(self.boxes):
            if x <= event.x <= right and y <= event.y <= bottom:
                self.focus = i
                if event.x >= right-72 and event.y <= y+26:
                    self.sim.toggle(i)
                self.draw()
                return

    def draw(self, event=None):
        c, s = self.c, self.sim
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        def text(x, y, value, color=INK, size=13, bold=False, anchor="w"):
            c.create_text(x, y, text=value, fill=color, anchor=anchor,
                          font=("Segoe UI", -size, "bold" if bold else "normal"))
        def box(x, y, r, b, color, edge=""):
            c.create_rectangle(x, y, r, b, fill=color, outline=edge)
        text(18, 21, f"Round {s.round:03d}", INK, 19, True)
        for k in range(2):
            x = 152+k*(W-160)/2
            trained, lost = s.stats[k]
            text(x, 14, NAMES[k], COLORS[k], 15, True)
            text(x, 34, f"{trained} completed   /   {lost} dropouts in total", MUTED)
        text(18, 60, "Select a phone to view its history. Click Plug in or Unplug to change both simulations.", MUTED)
        self.boxes = []
        cw, ch = (W-28)/5, (H-244)/4
        for i in range(N):
            x, y = 16+(i%5)*cw, 76+(i//5)*ch
            r, b = x+cw-7, y+ch-6
            self.boxes.append((x, y, r, b))
            box(x, y, r, b, "white", INK if i == self.focus else "#dce5eb")
            text(x+9, y+14, f"Phone {i+1:02d}", INK, 13, True)
            on = s.groups[0][i].is_charging
            box(r-67, y+4, r-5, y+24, "#d5f6e8" if on else BG)
            text(r-36, y+14, "Unplug" if on else "Plug in", COLORS[1] if on else MUTED, 12, True, "center")
            for k in range(2):
                level = s.groups[k][i].battery_level
                cy = y+26+(b-y-26)*(.25+.5*k)
                left, right = x+9, r-81
                box(left, cy-4, right, cy+4, "#e7edf2")
                if level:
                    box(left, cy-4, left+(right-left)*level/100, cy+4, COLORS[k])
                text(r-45, cy, f"{level:.1f}%", COLORS[k], 12, True, "center")
                state = s.status[k][i]
                text(r-9, cy, {"trained":"T", "dropout":"X"}.get(state, "-"),
                     "#b63624" if state == "dropout" else INK, 12, True, "e")
        i = self.focus
        p = s.groups[0][i]
        box(16, H-165, W-19, H-31, "white")
        text(28, H-149, f"Phone {i+1:02d}   /   {'Charging' if p.is_charging else 'On battery'}"
             f"   /   Training cost {p.drain_per_round} pp", INK, 14, True)
        text(W-31, H-149, "T trained     X dropout     - idle or ready", MUTED, 12, False, "e")
        start = max(0, s.round-100)
        for v in (100, 40, 0):
            y = H-54-v*.75
            text(58, y, f"{v}%", MUTED, 11, False, "e")
            c.create_line(66, y, W-42, y, fill="#d39842" if v == 40 else "#dde7ec", dash=(4, 3))
        for k in range(2):
            pts = [(66+j*(W-108)/max(1, s.round-start), H-54-v*.75)
                   for j,v in enumerate(s.history[k][i][start:])]
            if len(pts)>1:
                c.create_line(*pts, fill=COLORS[k], width=4 if k == 0 else 2)
            x, y = pts[-1]
            c.create_oval(x-3, y-3, x+3, y+3, fill=COLORS[k], outline="")
        text(66, H-42, f"Round {start}", MUTED, 11)
        text(W-40, H-42, f"Round {s.round}", MUTED, 11, False, "e")
        text(17, H-16, "Simulated rates in percentage points (pp)   |   Up to 5 clients per round   |   Battery-aware requires charging or above 40%", MUTED, 12)


if __name__ == "__main__":
    window = tk.Tk()
    Display(window)
    window.mainloop()
