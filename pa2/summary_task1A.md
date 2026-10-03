# IP-Based Stride Prefetcher

**Surface level:** For every load instruction, the prefetcher remembers where it accessed last and how big the jump was. If the instruction makes the same jump twice in a row, the prefetcher assumes it will keep doing that and grabs the next 3 cache lines before the CPU asks for them.

---

## Why is it needed?

Going to DRAM is very slow, hundreds of cycles. The prefetcher tries to guess what data we'll need and loads it into cache , so when the CPU asks, it's already there and is faster to fetch.

This code guesses by looking at **each instruction's own pattern**. That's the instruction pointer(IP), which is basically the address of the load instruction that made the access.

Example:

```c
for (int i = 0; i < 100; i++)
    sum += A[i];
```

It's the same load instruction running again and again. Say it touches these cache lines:

```text
100 → 102 → 104
   +2     +2        ← same jump twice

Prefetch ahead: 106, 108, 110
```

---

## Set design parameters

| Name | Value |Work |
|------|-------|--------------|
| `IP_TRACKER_COUNT` | 24 | We can only keep track of 24 different load instructions at once |
| `PREFETCH_DEGREE` | 3 | Once a pattern is found, we send 3 prefetches |
| `MASK_IP` | `0xFF` | We only use the lowest 8 bits of the IP |

---

## IP_TRACKER

It stores:

- `ip`: which instruction is this.
- `last_cl_addr`: the last cache line that instruction touched
- `last_stride`: the jump it made last time
- `lru`: how recently was this entry used

There are 24 tracker entries. If a new instruction shows up and all 24 are taken, the least recently used one gets thrown out and reused.

```text
lru = 0   → used most recently
lru = 23  → used least recently (this one gets kicked out when needed)
```

---

## Walking through the code


1. Turn the byte address into a cache line number (`uint64_t cl_addr = addr >> LOG2_BLOCK_SIZE;`). 
2. Chop the IP down to its low 8 bits using (`ip = ip & MASK_IP;`) where (`#define MASK_IP 0xFF`).
3. Search the 24 trackers for this IP.
4. **If it's a new IP**, take the LRU tracker, save the current line, set stride to 0, and return. No prefetch, because one address isn't enough to get a stride.
5. **If we've seen it before**, it does `stride = current line - last line`.
   - Stride is 0 (same line again). Ignore it.
   - Stride equals the last stride. Pattern confirmed, prefetch.
   - in both cases, update the tracker and mark it as most recently used.

### When do we prefetch?
Say
```text
Access 1: line 100 → new IP, this is saved in the tracker        (no prefetch)
Access 2: line 102 → stride is +2, last stride = 0    (no prefetch)
Access 3: line 104 → stride +2 , last stride=+2              → PREFETCH
```

It needs three accesses before it does anything

---

## How does it prefetch?
```
for (int i=0; i<PREFETCH_DEGREE; i++)
    uint64_t pf_address = (cl_addr + (stride*(i+1))) << LOG2_BLOCK_SIZE;
```

If the cl_addr is `X` and the stride is `S`, with degree 3 we prefetch:

```text
X + 1*S
X + 2*S
X + 3*S
```

`<< LOG2_BLOCK_SIZE`
converts the cache-line address back to a **byte address**.

The program works even if we have a negative stride, because `last_stride` is a signed integer.

So it would work even in a case such as below:

```
200 → 198 → 196 → 194
```
```
stride = -2
```
**It prefetches**
```
196 - 2 = 194
196 - 4 = 192
196 - 6 = 190
```

---

## Two things worth noticing

### 1.All prefetches stay inside the same 4 KB page

Before each prefetch, the code checks that the target address is on the same 4 KB page as the current access. If it isn't, it stops.
```
 if ((pf_address >> LOG2_PAGE_SIZE) != (addr >> LOG2_PAGE_SIZE))
                break;
```

```text
┌──────── current page ────────┐   ┌──── next page ────┐
│  current → prefetch   ✓      │   │   prefetch   ✗    │
└──────────────────────────────┘   └───────────────────┘
```

My understanding is that the next page might not be mapped, or might not be related to this data at all. Crossing pages makes things more complicated, so this simple prefetcher just doesn't do it.

### 2. Check how busy the MSHRs are

MSHRs track memory requests that are still in progress. Before each prefetch the code looks at how full they are:
```
if (MSHR.occupancy < (MSHR.SIZE>>1))
    prefetch_line(ip, addr, pf_address, FILL_L1, 0);
else
    prefetch_line(ip, addr, pf_address, FILL_L2, 0);
```
What this means:

```text
MSHR less than half full   → prefetch into L1
MSHR half full or more     → prefetch into L2
```

The reason why this is done is cache pollution. L1 is small, and if we keep filling it with speculative data that might never get used, we can push out data that actually matters. When things are busy, it's safer to put prefetches in L2, which has more room.

---

## LRU working
**CODE**
```
for (int i=0; i<IP_TRACKER_COUNT; i++) {
    if (trackers[i].lru < trackers[index].lru)
        trackers[i].lru++;
}

trackers[index].lru = 0;
```
Whenever a tracker is used:

- every tracker that was fresher than the index moves up by 1
- then the indexes `lru` is set to 0 (freshest)

When a new IP needs a spot, the tracker with `lru == 23` gets replaced.

---

## The whole thing as a flowchart

```text
              CPU load
                 │
          IP + address
                 │
     convert to cache line number
                 │
            mask the IP
                 │
      search the 24 trackers
          ┌──────┴──────┐
        found        not found
          │              │
          │      replace LRU entry,
          │      save address, return
          ▼
    calculate stride
          │
   stride == 0? ── yes ──► return
          │ no
          ▼
  same as last stride?
      ┌───┴───┐
     no      yes
      │       │
 update     pattern found
 tracker       │
        make 3 addresses
               │
   same 4 KB page? ── no ──► stop
               │ yes
               ▼
         check MSHR
        ┌──────┴──────┐
      low           high
       │              │
  prefetch → L1   prefetch → L2
```

---

## Other functions

| Function | What it does |
|----------|--------------|
| `l1d_prefetcher_initialize()` | Prints a startup message and gives the trackers starting LRU values 0 to 23 |
| `l1d_prefetcher_cache_fill()` | Does nothing. This prefetcher doesn't care about cache fills |

```
void CACHE::l1d_prefetcher_final_stats()
{
    cout << "CPU " << cpu
         << " L1D PC-based stride prefetcher final stats"
         << endl;

    cout << "Degree: "
         << PREFETCH_DEGREE
         << endl;
}
```
It only prints:
```
CPU X L1D PC-based stride prefetcher final stats
Degree: 3
```

The simulator also passes in `cache_hit`, `type`, and `critical_ip_flag`, but this code never uses them.

---
