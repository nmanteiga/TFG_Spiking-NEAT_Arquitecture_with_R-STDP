from .lif_neuron import LIFNeuron

'''
overall: initializing the memory, merging the sensory inputs with the delayed hidden spikes, accumulating the electrical
         currents, stepping the biology forward by one frame, and passing the controller actions out to Mario

with plastic=True the network also learns while it plays (R-STDP):
    traces       -> short memory of each node's recent spikes
    eligibility  -> per synapse: "was this synapse involved in a pre-before-post firing?"
    reward()     -> dopamine (reward better/worse than expected) turns eligibility into weight changes

with low_cost=True (stage 6) it learns with the same rule but does less work:
    gate             -> the weights only change when the reward was clearly better/worse than expected
    lazy eligibility -> an eligibility fades only when somebody reads it, not in every frame (as the traces already do)
'''

TINY = 1e-4     # traces / eligibilities below this are set to exactly 0 and skipped (event-driven: no work, no energy)


class SpikingNetwork:
    def __init__(self, genome, config, plastic=False, learning_rate=0.01, trace_decay=0.8, eligibility_decay=0.95,
                 a_plus=1.0, a_minus=1.0, reward_scale=15.0, baseline_rate=0.05,
                 low_cost=False, dopamine_threshold=0.05):
        ''' build the network '''

        # used on activate to save the info across spikes
        self.last_spikes = {}

        # identifies the sensory inputs and motor outputs which refer to what the AI sees and touches
        self.input_keys = config.genome_config.input_keys
        self.output_keys = config.genome_config.output_keys

        # instantiates a biological LIFNeuron for every node gene
        self.neurons = {}
        for node_id in genome.nodes:
            self.neurons[node_id] = LIFNeuron()

        # maps every active synapse with its pre-synaptic node, post-synaptic node, and weight.
        # lists (not tuples) so R-STDP can change the weight in place: connection[2] = new_weight
        self.connections = []
        for (connection_id,connection_gene) in genome.connections.items():
            if connection_gene.enabled:
                in_node, out_node = connection_id
                weight = connection_gene.weight
                self.connections.append([in_node, out_node, weight])

        # to measure the energy efficiency (read by energy_model.snn_energy)
        self.total_spikes = 0
        self.synaptic_operations = 0
        self.neuron_updates = 0         # one membrane update (leak) per neuron per frame
        self.input_spikes = 0           # active input pixels, to report how sparse the input really is
        self.frames = 0
        self.plasticity_updates = 0     # R-STDP synapse work: eligibility changes/decays + weight updates
        self.trace_updates = 0          # R-STDP node work: trace decays, computed lazily when a trace is read
        self.n_neurons = len(self.neurons)
        self.n_connections = len(self.connections)
        self.n_inputs = len(self.input_keys)
        self.potential_outputs = [0.0] * len(self.output_keys)   # one membrane potential per output (button)

        # ---------------------------------- R-STDP ----------------------------------
        # a learning rate of 0 (evolution can choose it) means no weight can ever change: then traces and eligibility
        # would be wasted work (and wasted energy), so the network behaves exactly as a non-plastic one
        self.plastic = plastic and learning_rate > 0.0
        if self.plastic:
            self.learning_rate = learning_rate          # how big each weight change is (step 4: evolved per genome)
            self.trace_decay = trace_decay              # traces fade x0.8 per frame  -> remember ~5 frames
            self.eligibility_decay = eligibility_decay  # eligibility fades x0.95     -> remember ~20 frames
            self.a_plus = a_plus                        # strength of "pre before post" (potentiation)
            self.a_minus = a_minus                      # strength of "post before pre" (depression)
            self.reward_scale = reward_scale            # game reward per frame is about -15..15 -> about -1..1
            self.baseline_rate = baseline_rate          # how fast the "expected reward" follows the real one
            self.weight_max = config.genome_config.weight_max_value

            # pre trace: every node that SENDS spikes through a synapse (inputs/pixels AND neurons)
            # post trace: every node that RECEIVES spikes through a synapse (only neurons: inputs receive nothing)
            # nodes without synapses get no trace: nobody would read it, so keeping it would be wasted work (energy)
            #
            # LAZY decay (Dec 2026, batch 3): a spike sets its trace to 1 and the trace then fades x trace_decay per
            # frame, so its value only depends on WHEN the node last spiked: value = trace_decay ** (frames since).
            # instead of fading every trace every frame, each trace keeps the frame of its last spike and the value
            # is looked up only when someone reads it (the eligibility, when a spike arrives / a neuron fires).
            # same values, bit for bit (the table is built by repeated multiplication, exactly as the old per-frame
            # fade), so the network plays exactly the same games; only the counted work (trace_updates) drops
            self.pre_nodes = {in_node for (in_node, _, _) in self.connections}
            self.post_nodes = {out_node for (_, out_node, _) in self.connections}
            self.pre_spike_frame = {}                   # node -> frame of its last (delivered) spike
            self.post_spike_frame = {}                  # node -> frame of its last fired spike
            self.trace_table = [1.0]                    # trace_table[k] = value k frames after the spike
            while self.trace_table[-1] * trace_decay >= TINY:
                self.trace_table.append(self.trace_table[-1] * trace_decay)
            # after len(trace_table) frames the trace is below TINY -> exactly 0 (as before)
            self._traces_read = set()                   # traces already decayed this frame (counted once)

            # one eligibility per synapse, same order as self.connections
            self.eligibility = [0.0] * len(self.connections)

            # LOW-COST learning (stage 6). with low_cost=False nothing changes: threshold 0 and a fade every frame
            self.low_cost = low_cost
            # gate: a smaller |dopamine| than this changes no weight (dopamine is about -1..1)
            self.dopamine_threshold = dopamine_threshold if low_cost else 0.0
            # lazy eligibility: the frame in which each eligibility was last brought up to date
            self.eligibility_frame = [0] * len(self.connections)

            # sign of every weight when the network is built: R-STDP may never flip it
            self.signs = [1.0 if weight >= 0.0 else -1.0 for (_, _, weight) in self.connections]

            self.output_set = set(self.output_keys)
            self.reward_average = 0.0                   # "expected reward" (running average)
            self.last_dopamine = 0.0                    # kept only to inspect / plot
        # ----------------------------------------------------------------------------


    def activate(self, inputs):
        ''' run one frame of the game at a time '''

        # pair two lists together into a dictionary
        # like this current_spikes[node_id] tells ian input node is active or not
        current_spikes = {node_id: val for node_id, val in zip(self.input_keys, inputs)}
        # adds the info to the previous spikes list
        current_spikes.update(self.last_spikes)

        self.frames += 1
        self.input_spikes += sum(1 for v in inputs if v > 0.0)
        self.neuron_updates += len(self.neurons)

        if self.plastic:
            # R-STDP step 1: the traces fade. nothing to do here any more: the fade is computed when a trace is read
            self._traces_read.clear()
            # R-STDP step 2: pre traces of the spikes DELIVERED this frame (before the connection loop, so the
            # eligibility below sees the pre spike that just arrived)
            for node_id, spike in current_spikes.items():
                if spike > 0.0 and node_id in self.pre_nodes:
                    self.pre_spike_frame[node_id] = self.frames   # trace = 1 (set, not +1: always-on pixels stay at 1)

        # preparing the accumulator
        incoming_currents = {}
        for node_id in self.neurons:
            incoming_currents[node_id] = 0.0

        '''
        preparing flow of signal accross connections:
            input neuron (pixels on the screen) -> hidden neuron -> output neuron (buttons)
            |--------------------- this part ----------------------|
        '''
        for (in_node, out_node, weight) in self.connections:
            if (current_spikes.get(in_node, 0.0) > 0.0):
                incoming_currents[out_node] += weight
                self.synaptic_operations += 1               # 1 synop executed

        '''
        for the flow between the hidden neuron and the output neuron, a principle called axon conduction delay is used
        axon conduction delay refers to the time the electrical signals travel accross the entire brain:
            -> If Neuron A spikes in frame t, its signal arrives at Neuron B in frame t+1
                this is why current_spikes.update(self.last_spikes) exists
        right now:
            input neuron (pixels on the screen) -> hidden neuron -> output neuron (buttons)
                                                |---------------- this part ----------------|
        '''
        outputs = []
        new_spikes = {}

        for node_id, neuron in self.neurons.items():
            spike = neuron.step(incoming_currents[node_id])
            new_spikes[node_id] = spike
            if spike > 0.0:
                self.total_spikes += 1

        if self.plastic:
            # R-STDP step 3: eligibility of every synapse
            self._update_eligibility(current_spikes, new_spikes)
            # R-STDP step 4: post traces of the spikes FIRED this frame. done AFTER the eligibility on purpose:
            # if a pre spike arrives and the post neuron fires in the same frame, that pre spike caused it, so the
            # depression ("post before pre") must only see post spikes from EARLIER frames
            for node_id, spike in new_spikes.items():
                if spike > 0.0 and node_id in self.post_nodes:
                    self.post_spike_frame[node_id] = self.frames

        # extract outputs in the EXACT order defined by self.output_keys
        outputs = [new_spikes.get(key, 0.0) for key in self.output_keys]
        # extract potentials in the EXACT order defined by self.output_keys
        # (the potentials are not in new_spikes: each LIFNeuron object keeps its own in after_leak)
        self.potential_outputs = [self.neurons[key].after_leak for key in self.output_keys]

        self.last_spikes = new_spikes
        return outputs


    # ---------------------------------- R-STDP ----------------------------------
    def reward(self, game_reward, chosen_action):
        '''
        called by the training script after every env.step(), with the reward of that frame and the index of the
        button that was pressed. turns eligibility into weight changes:
            dopamine   = reward - expected reward          (better or worse than expected?)
            new weight = weight + learning_rate * dopamine * eligibility
        '''
        if not self.plastic:
            return

        # dopamine: compare with the expected reward BEFORE updating it (otherwise the average already includes it)
        r = game_reward / self.reward_scale
        dopamine = r - self.reward_average
        self.reward_average += self.baseline_rate * (r - self.reward_average)
        self.last_dopamine = dopamine
        # low-cost gate: about as good as expected -> nothing worth learning, so no weight is touched.
        # the expected reward above is still updated: the network has to keep knowing what is normal
        if dopamine == 0.0 or abs(dopamine) < self.dopamine_threshold:
            return

        # only the output of the button that was actually pressed takes credit (or blame)
        chosen_output = self.output_keys[chosen_action]

        for i, connection in enumerate(self.connections):
            out_node = connection[1]
            if out_node in self.output_set and out_node != chosen_output:
                continue                                    # an output that was not chosen: leave it alone
            # (after the check above, so low-cost learning never pays to read an eligibility it will not use)
            e = self._read_eligibility(i) if self.low_cost else self.eligibility[i]
            if e == 0.0:
                continue                                    # not involved -> nothing to do

            weight = connection[2] + self.learning_rate * dopamine * e
            # keep the sign and the limits of the genome: positive stays in [0, max], negative in [-max, 0]
            if self.signs[i] > 0:
                weight = min(max(weight, 0.0), self.weight_max)
            else:
                weight = max(min(weight, 0.0), -self.weight_max)
            connection[2] = weight
            self.plasticity_updates += 1


    def _update_eligibility(self, current_spikes, new_spikes):
        ''' per synapse: fade, + if post fired (pre trace), - if pre arrived (post trace) '''
        for i, (in_node, out_node, _) in enumerate(self.connections):
            e = self.eligibility[i]

            # fade (skipped when it is already 0: event-driven). low-cost: not here, only when it is read
            if e != 0.0 and not self.low_cost:
                e *= self.eligibility_decay
                self.plasticity_updates += 1
                if abs(e) < TINY:
                    e = 0.0

            # which spikes happened at this synapse? (0 = none)
            post = pre = 0.0
            if current_spikes.get(in_node, 0.0) > 0.0:
                post = self._trace(self.post_spike_frame, out_node, "post")
            if new_spikes[out_node] > 0.0:
                pre = self._trace(self.pre_spike_frame, in_node, "pre")

            # low-cost: something is about to be added, so first bring the old value up to date
            if self.low_cost and (post > 0.0 or pre > 0.0):
                e = self._read_eligibility(i)

            # depression: the pre spike arrives AFTER the post neuron fired (post trace still from earlier frames)
            if post > 0.0:
                e -= self.a_minus * post
                self.plasticity_updates += 1

            # potentiation: the post neuron fires and the pre node was active just before (or now)
            if pre > 0.0:
                e += self.a_plus * pre
                self.plasticity_updates += 1

            self.eligibility[i] = e


    def _read_eligibility(self, i):
        '''
        low-cost learning: the eligibility of synapse i now. all the frames since it was last read are faded at once:
        value * eligibility_decay ** frames, one operation instead of one per frame (none if it is 0 or already read
        in this frame)
        '''
        e = self.eligibility[i]
        frames_passed = self.frames - self.eligibility_frame[i]
        if e != 0.0 and frames_passed > 0:
            e *= self.eligibility_decay ** frames_passed
            self.plasticity_updates += 1
            if abs(e) < TINY:
                e = 0.0
            self.eligibility[i] = e
        self.eligibility_frame[i] = self.frames
        return e


    def _trace(self, spike_frames, node_id, side):
        '''
        lazy trace: its value now, from the frame of its last spike (trace_table, see __init__). 0 if it never spiked
        or faded below TINY. the fade costs one operation (one table lookup) the first time a trace is read in a
        frame, and nothing when nobody reads it (the old version paid one per non-zero trace per frame)
        '''
        last = spike_frames.get(node_id)
        if last is None:
            return 0.0
        age = self.frames - last
        if age >= len(self.trace_table):
            return 0.0
        if age > 0 and (side, node_id) not in self._traces_read:
            self._traces_read.add((side, node_id))
            self.trace_updates += 1
        return self.trace_table[age]


    def reset_state(self):
        '''
        a new game for the SAME network (lifelong evaluation in eval.py): the neurons and the short-term memories
        (last spikes, traces, eligibility) start again from zero, but the weights learned so far and the expected
        reward (dopamine baseline) are kept, so the network carries what it learned into the next game
        '''
        self.last_spikes = {}
        for neuron in self.neurons.values():
            neuron.membrane_potential = neuron.resting_potential
            neuron.after_leak = 0.0
        self.potential_outputs = [0.0] * len(self.output_keys)
        if self.plastic:
            self.pre_spike_frame.clear()
            self.post_spike_frame.clear()
            self._traces_read.clear()
            self.eligibility = [0.0] * len(self.connections)

    # ----------------------------------------------------------------------------