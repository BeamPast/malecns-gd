import struct
import random
import array

num_neurons = 166700
synapses_per_neuron = 15
total_synapses = num_neurons * synapses_per_neuron

indptr = array.array("I", range(0, total_synapses + 1, synapses_per_neuron))
indices = array.array("I", (random.randrange(num_neurons) for _ in range(total_synapses)))
weights = array.array("f", (random.uniform(0.0, 2.5) for _ in range(total_synapses)))

input_ids = array.array("I", range(160))
motor_ids = array.array("I", [1001, 1002, 1003, 1004])

with open("resources/connectome.bin", "wb") as f:
    f.write(struct.pack("<IIII", num_neurons, total_synapses, len(input_ids), len(motor_ids)))
    indptr.tofile(f)
    indices.tofile(f)
    weights.tofile(f)
    input_ids.tofile(f)
    motor_ids.tofile(f)

print("Saved resources/connectome.bin successfully!")
