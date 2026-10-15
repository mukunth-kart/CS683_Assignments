#!/bin/bash

# ==========================================
# DEFINE YOUR COMMANDS HERE (Add, edit, or remove as needed)
# ==========================================
declare -a commands=(
    "bin/hashed_perceptron-no-spp-no-no-no-no-no-lru-lru-lru-dyn_irrip-lru-lru-lru-lru-1core-task3 -warmup_instructions 25000000 -simulation_instructions 25000000 -traces ../../traces/Trace1.gz"
    "bin/hashed_perceptron-no-spp-no-no-no-no-no-lru-lru-lru-dyn_irrip-lru-lru-lru-lru-1core-task3 -warmup_instructions 25000000 -simulation_instructions 25000000 -traces ../../traces/Trace2.gz"
    "bin/hashed_perceptron-no-spp-no-no-no-no-no-lru-lru-lru-dyn_irrip-lru-lru-lru-lru-1core-task3 -warmup_instructions 25000000 -simulation_instructions 25000000 -traces ../../traces/Trace3.gz"
)

# ==========================================
# AUTOMATED LOOP & PARSING
# ==========================================
for cmd in "${commands[@]}"; do
    echo "=================================================="
    echo "METRICS FOR: $cmd"
    echo "=================================================="
    output=$(eval "$cmd" 2>&1)

    echo "$output" | grep -E "CPU 0 cumulative IPC:|L2C.*MPKI:|^(MPKI:)|L1D"
    
    echo -e "\n"
done

echo "All simulations completed!"