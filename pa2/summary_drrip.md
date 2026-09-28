# Dynamic RRIP (DRRIP) Cache Replacement

## Overview

The policy utilizes **Set Dueling** (leader sets vs. follower sets) to sample the performance of both I-RRIP and RRIP. A predefined number of sets act as leaders for each policy, while the remaining (follower) sets dynamically adopt the policy that exhibits the better miss-rate or MPKI (Misses Per Kilo Instructions).

The hyper-parameters for the number of I-RRIP leader sets, RRIP leader sets, and follower sets are tunable and must be defined during simulation.

## Cache Configuration Architecture

The target architecture utilizes the following cache parameters:

| Cache Level | Sets | Associativity |
| --- | --- | --- |
| **L1D Cache** | 64 | 12-way |
| **L1I Cache** | 64 | 8-way |
| **L2C Cache** | 1024 | 8-way |
| **LLC Cache** | 2048 | 16-way |

## Implementation Details(TBD)

**File Location:** `replacement/dyn_irrip.l2c_repl`

The implementation focuses on overriding the standard cache replacement functions to introduce dynamic policy selection.

### Core Functions

* `l2c_find_victim()`
* The standard RRIP `find_victim()` logic is utilized here without major modifications.


* `l2c_update_replacement_state()`
* **The core of the DRRIP logic.**
* **Approach 1 (Threshold):** On a cache hit, increment the performance counter for the currently active policy. Recalculate the performance formula. If the value crosses the defined threshold, switch the cache replacement policy applied to the follower sets.
* **Approach 2 (PSEL Counter - Master Dueling):** Utilize a Policy Selection (PSEL) counter. Set dueling dictates that hits/misses in leader sets update this counter, and the Most Significant Bit (MSB) determines the global policy for follower sets.


* `l2c_initialize_replacement()`
* Standard initialization sequence inherited/adapted from the baseline RRIP implementation.


* `l2c_replacement_final_stats()`
* Outputs baseline metrics alongside custom DRRIP metrics (e.g., the number of cycles/times each policy was selected as the global leader).

## These are specifically for approach#1

### Decision Rule & Formula

The primary decision rule relies on a straightforward threshold comparison. The baseline formula analyzes instruction accesses and misses relative to total accesses:

```text
Decision Value = (instr_access + instr_misses) / (total_access + total_misses)

```

* **Example Threshold:** `0.25`
* If the value exceeds the threshold (or drops below it, depending on the chosen metric), the follower sets switch their replacement policy.

## Evaluation & Sensitivity Analysis

To determine the optimal configuration, a sensitivity analysis will be conducted against **5 different threshold values**. The goal is to observe performance variations and identify the threshold that best balances the strengths of I-RRIP and RRIP across the given workload.

## Action Plan & To-Do

* [ ] **Parameterize Code:** Ensure that `#I-RRIP sets`, `#RRIP sets`, `#follower sets`, the decision formula, and the threshold are all fully tunable from configuration files or command-line arguments.
* [ ] **Implement PSEL Counter:** Finalize whether to use the manual threshold calculation or standard MSB PSEL set-dueling logic for policy selection.
* [ ] **Define Metrics:** Select concrete metrics for final evaluation (e.g., MPKI, overall IPC, hit rate).
* [ ] **Run Sensitivity Analysis:** Execute workloads across 5 distinct thresholds.
* [ ] **Generate Visualizations:** Draw performance plots detailing the threshold sensitivity and parameter tuning results.