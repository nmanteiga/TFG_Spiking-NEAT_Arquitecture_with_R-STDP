"""
memoria_fig_rstdp.py -- Figure 5.4 of the memoria (R-STDP on one synapse). NOT part of the agent.

    python3 memoria/scripts/memoria_fig_rstdp.py        (run from the code folder)

Builds a tiny genome with the SAME SpikingNetwork the agents use (plastic=True, all the default R-STDP parameters):
    input A --(0.6)--> output 0      the synapse that is plotted
    input B --(1.2)--> output 0      makes the output fire on its own (for the depression case)
then plays a hand-made sequence of input spikes and game rewards, with output 0 always being the chosen action, and
saves memoria/imaxes/metodologia4.png: traces, eligibility, dopamine and weight of synapse A, frame by frame.
The learning rate is set high (0.3) so that the weight changes are visible; the inputs are illustrative.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neat

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, CODE)
from models.rstdp_genome import RSTDPGenome          # noqa: E402
from models.spiking_network import SpikingNetwork     # noqa: E402

OUT = os.path.join(CODE, "memoria", "imaxes", "metodologia4.png")
FRAMES = 30
LEARNING_RATE = 0.3
A, B, OUT_NODE = -1, -2, 0                           # input keys (cells 1 and 2) and output key (action 0)
SPIKES_A = {2, 3, 15}                                # 2,3: A makes the output fire (pre before post)
SPIKES_B = {14}                                      # 14: B makes the output fire, then A arrives at 15 (post before pre)
REWARDS = {6: 15.0, 18: 15.0}                        # game reward (Mario moves right) -> dopamine

INK, INK2, GRID_INK = "#191919", "#666666", "#e5e5e5"
PRE, POST = "#257de0", "#f47230"                      # categorical slots 1-2 of the reference palette

config = neat.config.Config(RSTDPGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                            os.path.join(CODE, "config-rstdp.txt"))
genome = RSTDPGenome(0)
genome.configure_new(config.genome_config)            # 12 output nodes, no connections (initial_connection = unconnected)
for key, weight in ((A, 0.6), (B, 1.2)):
    genome.add_connection(config.genome_config, key, OUT_NODE, weight, True, innovation=abs(key))
net = SpikingNetwork(genome, config, plastic=True, learning_rate=LEARNING_RATE)
syn = next(i for i, (i_n, o_n, _) in enumerate(net.connections) if (i_n, o_n) == (A, OUT_NODE))


def trace(spike_frames, node):
    """ the value the network would read now (same table as SpikingNetwork._trace, without counting the work) """
    last = spike_frames.get(node)
    if last is None or net.frames - last >= len(net.trace_table):
        return 0.0
    return net.trace_table[net.frames - last]


rows = {k: [] for k in ("pre", "post", "elig", "dopa", "weight")}
post_spikes = []
frames = list(range(1, FRAMES + 1))
for t in frames:
    inputs = [0.0] * len(net.input_keys)
    inputs[0] = 1.0 if t in SPIKES_A else 0.0
    inputs[1] = 1.0 if t in SPIKES_B else 0.0
    out = net.activate(inputs)
    if out[OUT_NODE] > 0:
        post_spikes.append(t)
    net.reward(REWARDS.get(t, 0.0), OUT_NODE)         # output 0 is the chosen action: its synapses take the credit
    rows["pre"].append(trace(net.pre_spike_frame, A))
    rows["post"].append(trace(net.post_spike_frame, OUT_NODE))
    rows["elig"].append(net.eligibility[syn])
    rows["dopa"].append(net.last_dopamine)
    rows["weight"].append(net.connections[syn][2])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(4, 1, figsize=(7, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 0.8, 1], "hspace": 0.18})
tr, el, do, we = axes

# traces + spikes
tr.plot(frames, rows["pre"], color=PRE, lw=1.6)
tr.plot(frames, rows["post"], color=POST, lw=1.6)
for t in SPIKES_A:
    tr.plot([t, t], [1.12, 1.32], color=PRE, lw=2)
for t in post_spikes:
    tr.plot([t, t], [1.38, 1.58], color=POST, lw=2)
tr.text(FRAMES + 0.3, 1.22, "pre spike (A)", color=INK, va="center", fontsize=8)
tr.text(FRAMES + 0.3, 1.48, "post spike", color=INK, va="center", fontsize=8)
tr.text(16.4, 0.84, "pre trace", color=PRE, fontsize=8)            # from frame 15 the two traces separate
tr.text(13.3, 0.55, "post trace", color=POST, fontsize=8, ha="right")
tr.text(5.0, 0.72, "both traces (pre and post\nspiked in frame 3)", color=INK2, fontsize=8)
tr.set_ylim(0, 1.65); tr.set_yticks([0, 0.5, 1]); tr.set_ylabel("traces")

# eligibility
el.axhline(0, color=INK2, lw=0.8)
el.plot(frames, rows["elig"], color=INK, lw=1.6)
el.text(4.5, 0.3, "potentiation: pre before post", color=INK2, fontsize=8, va="center")
el.text(15.4, -0.45, "depression: post before pre", color=INK2, fontsize=8, va="center")
el.set_ylabel("eligibility")
el.set_ylim(-0.6, 1.15)

# dopamine
do.axhline(0, color=INK2, lw=0.8)
do.bar(frames, rows["dopa"], width=0.5, color=INK, zorder=2)
do.text(6.5, 0.8, "reward better than expected", color=INK2, fontsize=8, va="center")
do.set_ylabel("dopamine")
do.set_ylim(-0.2, 1.15)

# weight
we.plot(frames, rows["weight"], color=INK, lw=1.6, drawstyle="steps-post")
w0, w1, w2 = rows["weight"][0], rows["weight"][6], rows["weight"][-1]
we.text(6.4, w0 + 0.07, "stronger: it helped cause the spike", color=INK2, fontsize=8, va="center")
we.text(18.4, w2 - 0.07, "weaker: it did not", color=INK2, fontsize=8, va="center")
we.set_ylabel("weight of A")
we.set_xlabel("frame")
pad = 0.12 * (max(rows["weight"]) - min(rows["weight"]))
we.set_ylim(min(rows["weight"]) - pad - 0.1, max(rows["weight"]) + pad + 0.08)

for ax in axes:
    ax.grid(axis="y", color=GRID_INK, lw=0.6, zorder=0)
    ax.set_xlim(0.5, FRAMES + 0.5)
we.set_xticks(range(0, FRAMES + 1, 2))

fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("saved", OUT)
print("post spikes", post_spikes, "| weight", f"{w0:.3f} -> {w1:.3f} -> {w2:.3f}",
      "| eligibility min/max", f"{min(rows['elig']):.2f}/{max(rows['elig']):.2f}",
      "| dopamine at rewards", [f"{rows['dopa'][t - 1]:.2f}" for t in REWARDS])
