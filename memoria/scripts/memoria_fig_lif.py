"""
memoria_fig_lif.py -- Figure 5.3 of the memoria (one LIF neuron over a few frames). NOT part of the agent.

    python3 memoria/scripts/memoria_fig_lif.py        (run from the code folder)

Feeds a hand-made sequence of incoming currents (the summed weights of the spikes that arrive in each frame) to the
SAME LIFNeuron class the agents use (threshold 1, leak 0.9) and saves memoria/imaxes/metodologia3.png:
    top:    incoming current per frame (positive = excitatory, negative = inhibitory)
    bottom: membrane potential after the leak; a vertical drop to 0 = spike + reset
The inputs are illustrative, not taken from a trained network.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, CODE)
from models.lif_neuron import LIFNeuron     # noqa: E402  (the agents' neuron)

OUT = os.path.join(CODE, "memoria", "imaxes", "metodologia3.png")
FRAMES = 25
CURRENT = {2: 0.35, 3: 0.35, 4: 0.35, 5: 0.35,      # weak inputs add up -> spike
           9: 0.5, 10: 0.5,                         # then no input: the potential leaks away
           14: -1.0,                                # inhibitory input: clamped at 0
           16: 1.2,                                 # one strong input: spike at once
           19: 0.35, 20: 0.35, 21: 0.35}            # stays below the threshold: no spike

INK, INK2, GRID_INK = "#191919", "#666666", "#e5e5e5"
EXC, INH = "#257de0", "#f47230"                     # categorical slots 1-2 of the reference palette

neuron = LIFNeuron()
xs, ys, spikes, after = [0], [0.0], [], []
for t in range(1, FRAMES):
    fired = neuron.step(CURRENT.get(t, 0.0)) > 0
    after.append((t, neuron.after_leak))
    xs.append(t); ys.append(neuron.after_leak)
    if fired:
        spikes.append(t)
        xs.append(t); ys.append(0.0)                # reset to the resting potential

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, (top, bot) = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.12})

# incoming current
for t, c in CURRENT.items():
    top.bar(t, c, width=0.5, color=EXC if c > 0 else INH, zorder=2)
top.axhline(0, color=INK2, lw=0.8)
top.set_ylabel("incoming\ncurrent")
top.set_ylim(-1.15, 1.35)
top.text(2.6, 0.55, "excitatory", color=INK, fontsize=8)
top.text(14.4, -0.95, "inhibitory", color=INK, fontsize=8)

# membrane potential
bot.axhline(1.0, color=INK2, lw=1, ls="--")
bot.text(7, 1.03, "threshold", color=INK2, ha="center", va="bottom", fontsize=8)
bot.plot(xs, ys, color=INK, lw=1.6, zorder=3)
bot.plot([t for t, _ in after], [v for _, v in after], "o", color=INK, ms=3.5, zorder=4)
for t in spikes:
    bot.annotate("", xy=(t, 1.42), xytext=(t, 1.15), arrowprops=dict(arrowstyle="-|>", color=EXC, lw=1.6))
    bot.text(t, 1.45, "spike", color=INK, ha="center", va="bottom", fontsize=8)

notes = [(0.3, 1.3, "integrate:\ninputs add up", "left"),
         (11.2, 0.86, "leak: x0.9\nper frame", "left"),
         (5.25, 0.08, "reset", "left"),
         (21, 1.2, "below threshold:\nno spike", "center")]
for x, y, s, ha in notes:
    bot.text(x, y, s, color=INK2, ha=ha, va="center", fontsize=8)
bot.annotate("clamped at 0", xy=(14, 0.0), xytext=(13.3, 0.27), color=INK2, ha="right", va="center", fontsize=8,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=3))

bot.set_ylim(-0.05, 1.7)
bot.set_ylabel("membrane potential")
bot.set_xlabel("frame")
bot.set_xlim(0, FRAMES)
bot.set_xticks(range(0, FRAMES + 1, 2))
for ax in (top, bot):
    ax.grid(axis="y", color=GRID_INK, lw=0.6, zorder=0)

fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("saved", OUT, "| spikes at frames", spikes)
