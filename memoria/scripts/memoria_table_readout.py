"""
memoria_table_readout.py -- numbers of Table 5.2 of the memoria (how often the output neurons are silent or tied).
NOT part of the agent.

    python3 memoria/scripts/memoria_table_readout.py        (run from the code folder, ~5 min)

Replays the five SNN winners (spike readout) and the five Control winners (potential readout) on the 31 starts of the
robustness test (0..30 do-nothing frames, level 1-1, same game rules as training) and counts the frames in which no
output neuron spiked and in which two or more spiked.
"""
import os, sys, glob, pickle, numpy as np, neat
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace
from preprocessing_module import preprocess_state
from models.spiking_network import SpikingNetwork
from models.rstdp_genome import RSTDPGenome

def cfg(genome_cls, f):
    return neat.config.Config(genome_cls, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, f)

GROUPS = {"snn": (neat.DefaultGenome, "config-spiking.txt", "logs/logs_machine2/seed_10[1-5]_*"),
          "snn_potential": (RSTDPGenome, "config-rstdp.txt", "logs/logs_machine3/seed_50[1-5]_*")}
env = JoypadSpace(gym_super_mario_bros.make("SuperMarioBros-1-1-v0"), COMPLEX_MOVEMENT)
for kind, (G, cf, pat) in GROUPS.items():
    config = cfg(G, cf)
    for d in sorted(glob.glob(pat)):
        genome = pickle.load(open(os.path.join(d, "winner.pkl"), "rb"))
        tot = silent = multi = 0
        for noops in range(31):
            net = SpikingNetwork(genome, config)
            state, info = env.reset()
            for _ in range(noops): state, *_ , info = env.step(0)
            done, max_x, stuck = False, 0, 0
            while not done:
                out = net.activate(preprocess_state(state))
                n = sum(1 for v in out if v > 0)
                tot += 1; silent += n == 0; multi += n >= 2
                a = int(np.argmax(out)) if kind == "snn" else int(np.argmax(net.potential_outputs))
                state, r, term, trunc, info = env.step(a)
                done = term or trunc or info["flag_get"]
                if info["x_pos"] > max_x: max_x, stuck = info["x_pos"], 0
                else: stuck += 1
                if stuck > 250: done = True
        print(f"{kind:14s} {os.path.basename(d)[:8]} frames {tot:6d}  no output spike {silent/tot:6.1%}  2+ output spikes {multi/tot:6.1%}", flush=True)
