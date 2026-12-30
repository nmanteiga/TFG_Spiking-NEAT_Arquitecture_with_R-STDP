"""
memoria_fig_encoding.py -- Figure 5.2 of the memoria (observation encoding). NOT part of the agent.

    python3 memoria/scripts/memoria_fig_encoding.py        (run from the code folder)

Walks right for a few frames in levels 1-1 and 1-2, encodes the frame with the SAME function the agents use
(preprocessing_module.preprocess_state) and saves memoria/imaxes/metodologia2.png:
    left:  the game frame, with the score bar shaded and the 13x13 grid drawn over the play area
    right: the 169 binary inputs that the network receives (black = active)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, CODE)
from preprocessing_module import preprocess_state, HUD_HEIGHT, GRID     # noqa: E402  (the agents' encoding)

OUT = os.path.join(CODE, "memoria", "imaxes", "metodologia2.png")
FRAMES = {"1-1": 120, "1-2": 60}    # frames walking right: Mario, an enemy and blocks on screen, before any death
RIGHT = 1                           # COMPLEX_MOVEMENT[1] = ['right']


def frame_of(level, steps):
    """ the frame after walking right for `steps` frames (the emulator is deterministic: always the same frame) """
    env = JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0"), COMPLEX_MOVEMENT)
    state, _ = env.reset()
    for _ in range(steps):
        state, *_ = env.step(RIGHT)
    env.close()
    return state


def draw_grid(ax, width, height, colour):
    """ the 13x13 cells over the play area only (below the score bar) """
    xs = [width * k / GRID for k in range(GRID + 1)]
    ys = [HUD_HEIGHT + (height - HUD_HEIGHT) * k / GRID for k in range(GRID + 1)]
    ax.vlines(xs, HUD_HEIGHT, height, color=colour, lw=0.5)
    ax.hlines(ys, 0, width, color=colour, lw=0.5)


def score_bar(ax, width, text_colour):
    ax.axhspan(0, HUD_HEIGHT, color="0.25", alpha=0.85, lw=0)
    ax.text(width / 2, HUD_HEIGHT / 2, "score bar (removed)", color=text_colour, ha="center", va="center", fontsize=8)


plt.rcParams.update({"font.size": 10})
fig, axes = plt.subplots(len(FRAMES), 2, figsize=(8, 3.9 * len(FRAMES)), gridspec_kw={"wspace": 0.06, "hspace": 0.18})

for row, (level, steps) in zip(axes, FRAMES.items()):
    frame = frame_of(level, steps)
    inputs = preprocess_state(frame).reshape(GRID, GRID)
    height, width = frame.shape[:2]

    # both panels use the frame's coordinates, so each cell sits at the same height as the part of the frame it encodes
    ax = row[0]
    ax.imshow(frame, interpolation="nearest")
    draw_grid(ax, width, height, colour="white")
    score_bar(ax, width, "white")
    ax.set_title(f"Level {level}: game frame")

    ax = row[1]
    ax.imshow(inputs, cmap="Greys", vmin=0, vmax=1, interpolation="nearest", extent=(0, width, height, HUD_HEIGHT))
    draw_grid(ax, width, height, colour="0.65")
    score_bar(ax, width, "white")
    ax.set_title(f"Encoded input: {int(inputs.sum())} of {GRID * GRID} active")

    for ax in row:
        ax.set_xlim(0, width); ax.set_ylim(height, 0)

for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])

fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("saved", OUT)
