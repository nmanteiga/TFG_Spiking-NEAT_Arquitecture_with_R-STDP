"""
train_common.py -- ONE training protocol for every group (batch 3, Dec 2026)

    python3 train_common.py <kind> <seed>
    python3 train_common.py <kind> <seed> --resume logs/seed_<seed>_<date>   -> continues an interrupted run
    ... --generations 1000   -> extension: go on up to 1000 generations (default: MAX_GENERATIONS)

kinds (the same names eval.py and stats.py use):
    ann            standard NEAT (recurrent network), button = the output with the highest value
    snn            spiking NEAT, button = the output that spiked (argmax of the output spikes)
    snn_potential  control: spiking NEAT, button = the most charged output (membrane potential), no learning
    rstdp          spiking NEAT + R-STDP: most charged output, and it learns while it plays
    rstdp_lowcost  the same as rstdp with low-cost learning (stage 6, see models/spiking_network.py)

why: batches 1 and 2 trained each family with its own protocol (train_baseline.py / train_spiking.py: one game,
always from the same start; train_rstdp.py: 2 games from random starts), so the groups did not even learn the same
task. here every kind plays exactly the same games, so each group differs from the previous one in ONE thing:
    ann -> snn (neuron model) -> snn_potential (action choice) -> rstdp (learning while playing)

the protocol:
    - at most MAX_GENERATIONS generations: the main comparison
    - extension (decided 20 Dec 2026, the same for every group): the runs that have not solved the level by then go on
      up to --generations. what they had at MAX_GENERATIONS is kept in winner_500.pkl and run_summary_500.json, and
      winner.pkl / run_summary.json are always the end of the run
    - every genome plays GAMES games per generation, each after a number of do-nothing frames (0..30, the enemies are
      then in slightly different places). the starts are drawn once per generation and are the SAME for every genome,
      so no genome gets easier games by luck. new starts every generation
    - every game starts from the genome's weights (for R-STDP: what it learned is discarded after the game)
    - fitness = average over the GAMES games of (game reward + 100000 if the flag is reached). it only reaches the
      threshold (100000) when the genome wins ALL its games
    - check before "solved": a genome that reaches the threshold also plays CHECK_GAMES other starts and must win at
      least CHECK_WINS. if it does not, its fitness becomes the average over all the games it played (GAMES +
      CHECK_GAMES), which is what it is really worth, and the run goes on

the Lamarckian variant is not here (train_rstdp.py --lamarckian, batch 2)
"""
import csv, datetime, json, os, pickle, random, sys, time

import gym_super_mario_bros
import neat
import numpy as np
from codecarbon import OfflineEmissionsTracker
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace

from preprocessing_module import preprocess_state
from models.spiking_network import SpikingNetwork
from models.rstdp_genome import RSTDPGenome

MAX_GENERATIONS = 500       # batches 1-2: 1500. lowered to save time (8 of the 18 solved runs had needed more than 500).
                            # must be a multiple of the checkpoint interval (10), so the extension can start from here
GAMES = 3                   # games per genome per generation (batch 2: 2)
CHECK_GAMES = 8             # extra games for a genome that reaches the threshold
CHECK_WINS = 6              # ... of which it has to win at least this many to count as solved
FITNESS_THRESHOLD = 100000  # = all GAMES games won (overrides the value in the config files)
WIN_BONUS = 100000
MAX_NOOP_START = 30         # starts: 0..30 do-nothing frames (the same range eval.py tests)
MAX_STUCK = 250             # game over after 250 frames without moving forward
NOOP = 0                    # COMPLEX_MOVEMENT[0] = ['NOOP']

CONFIGS = {"ann": "config-MarI-O_NEAT.txt", "snn": "config-spiking.txt",
           "snn_potential": "config-rstdp.txt", "rstdp": "config-rstdp.txt", "rstdp_lowcost": "config-rstdp.txt"}
PLASTIC = ("rstdp", "rstdp_lowcost")        # the kinds that learn while they play
USAGE = __doc__.split("kinds")[0]

if len(sys.argv) < 3 or sys.argv[1] not in CONFIGS or not sys.argv[2].isdigit():
    sys.exit(USAGE)
KIND = sys.argv[1]
SEED = int(sys.argv[2])
RESUME_DIR = sys.argv[sys.argv.index("--resume") + 1] if "--resume" in sys.argv else None
LIMIT = int(sys.argv[sys.argv.index("--generations") + 1]) if "--generations" in sys.argv else MAX_GENERATIONS
GENOME = RSTDPGenome if KIND == "snn_potential" or KIND in PLASTIC else neat.DefaultGenome

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, COMPLEX_MOVEMENT)

TRAIN_STARTS, CHECK_STARTS = [], []     # set at the start of every generation (StartsReporter)


def starts_for(generation):
    ''' the starts of a generation: GAMES for training + CHECK_GAMES different ones for the check. own random
    generator (seed + generation): reproducible, the same after a resume, and it does not touch neat's random '''
    rng = random.Random(SEED * 100000 + generation)
    starts = rng.sample(range(MAX_NOOP_START + 1), GAMES + CHECK_GAMES)
    return starts[:GAMES], starts[GAMES:]


class StartsReporter(neat.reporting.BaseReporter):
    ''' draws the starts of each generation before its genomes are evaluated '''
    def start_generation(self, generation):
        global TRAIN_STARTS, CHECK_STARTS
        TRAIN_STARTS, CHECK_STARTS = starts_for(generation)
        print(f"starts: {TRAIN_STARTS} (check: {CHECK_STARTS})")


def new_net(genome, config):
    ''' a fresh network: every game starts from the genome's weights '''
    if KIND == "ann":
        return neat.nn.RecurrentNetwork.create(genome, config)
    if KIND == "snn":
        return SpikingNetwork(genome, config)
    return SpikingNetwork(genome, config, plastic=KIND in PLASTIC, learning_rate=genome.learning_rate,
                          low_cost=KIND == "rstdp_lowcost")


def play_game(genome, config, noops):
    ''' one game after `noops` do-nothing frames -> (fitness, won, frames) '''
    net = new_net(genome, config)
    state, info = env.reset()
    for _ in range(noops):                          # mario stands still, the enemies move
        state, reward, terminated, truncated, info = env.step(NOOP)

    fitness, frames, done, won = 0.0, 0, False, False
    max_x, stuck = 0, 0
    while not done:
        output = net.activate(preprocess_state(state))
        if KIND in ("ann", "snn"):
            action = int(np.argmax(output))
        else:
            action = int(np.argmax(net.potential_outputs))
        state, reward, terminated, truncated, info = env.step(action)
        if KIND in PLASTIC:
            net.reward(reward, action)              # R-STDP: learn from this frame's reward
        fitness += reward
        frames += 1
        done = terminated or truncated
        if info['flag_get']:
            fitness += WIN_BONUS
            won, done = True, True
        if info['x_pos'] > max_x:
            max_x, stuck = info['x_pos'], 0
        else:
            stuck += 1
        if stuck > MAX_STUCK:
            done = True
    return fitness, won, frames


def eval_genomes(genomes, config):
    all_won = verified = 0
    for genome_id, genome in genomes:
        games = [play_game(genome, config, n) for n in TRAIN_STARTS]
        genome.fitness = sum(g[0] for g in games) / len(games)
        genome.frames = sum(g[2] for g in games)
        if genome.fitness >= config.fitness_threshold:
            # won all its games: check it on other starts before it can end the run
            all_won += 1
            check = [play_game(genome, config, n) for n in CHECK_STARTS]
            genome.check_wins = sum(g[1] for g in check)
            if genome.check_wins >= CHECK_WINS:
                verified += 1
                print(f">>> genome {genome_id} won all {GAMES} games and {genome.check_wins}/{CHECK_GAMES} check games: SOLVED")
            else:
                genome.fitness = sum(g[0] for g in games + check) / (len(games) + len(check))
                print(f"    genome {genome_id} won all {GAMES} games but only {genome.check_wins}/{CHECK_GAMES} "
                      f"check games -> fitness {genome.fitness:.0f}")

    best = max(genomes, key=lambda x: x[1].fitness)[1]
    line = f"Gen Best -> Fitness: {best.fitness:.1f} | Frames: {best.frames} | won all games: {all_won}, solved: {verified}"
    if KIND in PLASTIC:
        rates = [g.learning_rate for _, g in genomes]
        line += f" | Learning rate: {best.learning_rate:.4f} (population mean {np.mean(rates):.4f})"
    print(line)


class EnergySaver(neat.reporting.BaseReporter):
    ''' writes CodeCarbon's numbers to emissions.csv after every generation, so a crash only loses one generation '''
    def __init__(self, tracker):
        self.tracker = tracker

    def end_generation(self, config, population, species_set):
        self.tracker.flush()

    def __getstate__(self):
        # the checkpoints pickle the reporters and the tracker cannot be pickled (on resume new ones are added)
        return {"tracker": None}


def read_codecarbon(log_dir):
    """ emissions.csv: one row per generation with the running totals of each CodeCarbon session (a resumed run has
    several sessions) -> last row of each session, summed: (kWh, kg CO2eq, CPU-only kWh, seconds measured) """
    path = os.path.join(log_dir, "emissions.csv")
    if not os.path.exists(path):
        return None, None, None, None
    with open(path, newline="") as f:
        sessions = {r["run_id"]: r for r in csv.DictReader(f)}
    if not sessions:
        return None, None, None, None
    return tuple(sum(float(r[k]) for r in sessions.values())
                 for k in ("energy_consumed", "emissions", "cpu_energy", "duration"))


def last_checkpoint(log_dir):
    names = [n for n in os.listdir(log_dir) if n.startswith("neat-checkpoint-")]
    if not names:
        return None
    return os.path.join(log_dir, max(names, key=lambda n: int(n.rsplit("-", 1)[1])))


def keep_main_result(log_dir, population):
    ''' start of the extension of a run that had already ended at MAX_GENERATIONS: its winner and summary get the _500
    names before anything can overwrite them, and neat gets its best genome back (a checkpoint does not save it) '''
    tag = f"_{MAX_GENERATIONS}"
    for name, ext in (("winner", ".pkl"), ("run_summary", ".json")):
        old, kept = os.path.join(log_dir, name + ext), os.path.join(log_dir, name + tag + ext)
        if os.path.exists(old) and not os.path.exists(kept):
            os.replace(old, kept)
    winner = os.path.join(log_dir, f"winner{tag}.pkl")
    if population.generation == MAX_GENERATIONS and os.path.exists(winner):
        with open(winner, "rb") as f:
            best = pickle.load(f)
        population.best_genome = population.population.get(best.key, best)


def seconds_before(log_dir):
    ''' extension: (train_seconds, cpu_seconds) of the first MAX_GENERATIONS generations, to add them to the total '''
    path = os.path.join(log_dir, f"run_summary_{MAX_GENERATIONS}.json")
    if not os.path.exists(path):
        return 0.0, 0.0
    with open(path) as f:
        summary = json.load(f)
    return summary["train_seconds"], summary["cpu_seconds"]


def run():
    here = os.path.dirname(os.path.abspath(__file__))
    config = neat.config.Config(GENOME, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                os.path.join(here, CONFIGS[KIND]))
    config.fitness_threshold = FITNESS_THRESHOLD

    population = None
    if RESUME_DIR:
        log_dir = os.path.abspath(RESUME_DIR)
        checkpoint = last_checkpoint(log_dir)
        if checkpoint:          # the checkpoint also restores python's random state and the config
            population = neat.Checkpointer.restore_checkpoint(checkpoint)
            config = population.config
            config.fitness_threshold = FITNESS_THRESHOLD
            print(f"--- RESUMING FROM {checkpoint} (generation {population.generation}) ---")
            if population.generation >= MAX_GENERATIONS and LIMIT > MAX_GENERATIONS:
                keep_main_result(log_dir, population)
    else:
        log_dir = os.path.join(here, "logs", f"seed_{SEED}_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}")
        os.makedirs(log_dir, exist_ok=True)
    if population is None:
        population = neat.Population(config)
    start_generation = population.generation

    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(StartsReporter())            # after StdOut: neat's generation header comes first
    population.add_reporter(neat.StatisticsReporter())
    checkpointer = neat.Checkpointer(10, filename_prefix=os.path.join(log_dir, "neat-checkpoint-"))
    checkpointer.last_generation_checkpoint = start_generation
    population.add_reporter(checkpointer)

    # CodeCarbon: RAPL if readable (whole CPU package: split by cpu_seconds between parallel runs), else CPU load
    tracker = OfflineEmissionsTracker(country_iso_code="ESP", project_name=f"{KIND}_seed_{SEED}", output_dir=log_dir,
                                      measure_power_secs=5, log_level="warning", tracking_mode="process")
    population.add_reporter(EnergySaver(tracker))
    before = seconds_before(log_dir) if start_generation >= MAX_GENERATIONS else (0.0, 0.0)
    t0, cpu0 = time.time(), time.process_time()
    winner = None
    tracker.start()
    try:
        for stop in (MAX_GENERATIONS, LIMIT):       # two parts only when LIMIT is larger: neat just goes on
            if population.generation < stop:
                winner = population.run(eval_genomes, stop - population.generation)
                if winner.fitness >= FITNESS_THRESHOLD:
                    break                           # solved
                if stop < LIMIT:
                    save_results(log_dir, winner, population, config, start_generation, stop,
                                 before[0] + time.time() - t0, before[1] + time.process_time() - cpu0, f"_{stop}")
    finally:
        tracker.stop()
    if winner is None:
        sys.exit(f"nothing to train: {log_dir} is already at generation {population.generation} (limit {LIMIT})")
    save_results(log_dir, winner, population, config, start_generation, LIMIT,
                 before[0] + time.time() - t0, before[1] + time.process_time() - cpu0)
    env.close()


def save_results(log_dir, winner, population, config, start_generation, limit, train_seconds, cpu_seconds, tag=""):
    ''' winner<tag>.pkl + run_summary<tag>.json (tag "_500": the main comparison of a run that goes on) '''
    with open(os.path.join(log_dir, f"winner{tag}.pkl"), "wb") as f:
        pickle.dump(winner, f)

    kwh, kg, cpu_kwh, measured_seconds = read_codecarbon(log_dir)
    summary = {"kind": KIND, "seed": SEED, "protocol": "common (batch 3)", "generations": population.generation,
               "solved": bool(winner.fitness >= config.fitness_threshold), "fitness_threshold": config.fitness_threshold,
               "max_generations": limit, "games": GAMES, "check_games": CHECK_GAMES,
               "check_wins": CHECK_WINS, "max_noop_start": MAX_NOOP_START,
               "train_seconds": train_seconds, "cpu_seconds": cpu_seconds, "training_kwh": kwh,
               "training_kg_co2eq": kg, "training_cpu_kwh": cpu_kwh, "measured_seconds": measured_seconds,
               "resumed_from_generation": start_generation,
               "winner_learning_rate": getattr(winner, "learning_rate", None)}
    with open(os.path.join(log_dir, f"run_summary{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Run summary:", summary)


if __name__ == "__main__":
    random.seed(SEED)           # neat's random choices (the starts use their own generator, see starts_for)
    np.random.seed(SEED)
    print(f"--- STARTING {KIND} RUN, SEED {SEED}: {GAMES} games per genome, same starts for all, "
          f"max {LIMIT} generations ---")
    run()
