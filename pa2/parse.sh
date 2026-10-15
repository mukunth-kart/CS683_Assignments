#!/bin/bash

# Read stdin into a variable while printing it to the screen live
output=$(cat)

echo "========================================"d
echo "EXTRACTED SUMMARY METRICS:"
echo "========================================"

# Extract specific lines using grep/awk
echo "$output" | grep -E "CPU 0 cumulative IPC:|L2C.*MPKI:|^(MPKI:)|L1D"