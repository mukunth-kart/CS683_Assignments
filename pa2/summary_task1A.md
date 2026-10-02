# IP-Based Stride Prefetcher: My Notes

**Short version:** For every load instruction, the prefetcher remembers where it accessed last and how big the jump was. If the instruction makes the same jump twice in a row, the prefetcher assumes it will keep doing that and grabs the next 3 cache lines before the CPU asks for them.

---

## Why does this even exist?

Going to DRAM is slow, hundreds of cycles slow. If the CPU has to wait that long every time it misses, everything crawls. A prefetcher tries to guess what data you'll need soon and loads it into cache early, so when the CPU asks, it's already there.

This one guesses by looking at **each instruction's own pattern**. That's the "IP-based" part. IP means instruction pointer, which is basically the address of the load instruction that made the access.

Take a simple loop:

```c
for (int i = 0; i < 100; i++)
    sum += A[i];
```

It's the same load instruction running again and again. Say it touches these cache lines:

```text
100 → 102 → 104
   +2     +2        ← same jump twice, looks like a pattern

Prefetch ahead: 106, 108, 110
```

---

## The settings at the top of the file

| Name | Value | What it does |
|------|-------|--------------|
| `IP_TRACKER_COUNT` | 24 | We can only keep track of 24 different load instructions at once |
| `PREFETCH_DEGREE` | 3 | Once a pattern is found, we send 3 prefetches |
| `MASK_IP` | `0xFF` | We only use the lowest 8 bits of the IP |

---

## The tracker (one notebook per instruction)

I think of each `IP_TRACKER` as a little notebook about one load instruction. It stores:

- `ip`: which instruction this notebook is for
- `last_cl_addr`: the last cache line that instruction touched
- `last_stride`: the jump it made last time
- `lru`: how recently we used this notebook

There are 24 notebooks. If a new instruction shows up and all 24 are taken, the least recently used one gets wiped and reused.

```text
lru = 0   → used most recently
lru = 23  → used least recently (this one gets kicked out next)
```

---

## What happens on every memory access

All of this is in `l1d_prefetcher_operate()`.

1. Turn the byte address into a cache line number (`addr >> LOG2_BLOCK_SIZE`). We care about lines, not bytes.
2. Chop the IP down to its low 8 bits.
3. Search the 24 trackers for this IP.
4. **If it's a new IP**, take the LRU tracker, save the current line, set stride to 0, and return. No prefetch, because one address isn't enough to get a stride.
5. **If we've seen it before**, work out `stride = current line - last line`.
   - Stride is 0 (same line again)? Ignore it.
   - Stride equals the last stride? Pattern confirmed, so prefetch.
   - Either way, update the tracker and mark it as most recently used.

### So when does the first prefetch actually happen?

```text
Access 1: line 100 → brand new IP, just remember it         (no prefetch)
Access 2: line 102 → stride is +2, but last stride was 0    (no prefetch)
Access 3: line 104 → stride +2 again, matches!              → PREFETCH
```

It needs three accesses before it does anything. That's the price of being careful.

---

## What exactly gets prefetched

If the current line is `X` and the stride is `S`, with degree 3 we prefetch:

```text
X + 1*S
X + 2*S
X + 3*S
```

Going forward:

```text
100 → 102 → 104     stride = +2
Prefetch: 106, 108, 110
```

Going backward works too, because `last_stride` is a signed integer:

```text
200 → 198 → 196     stride = -2
Prefetch: 194, 192, 190
```

One thing I kept mixing up: **degree** is *how many* prefetches we send (3), and **distance** is *how far ahead* they reach (1x, 2x, 3x the stride).

---

## Two safety checks

### 1. Stay inside the same 4 KB page

Before each prefetch, the code checks that the target address is on the same 4 KB page as the current access. If it isn't, it stops.

```text
┌──────── current page ────────┐   ┌──── next page ────┐
│  current → prefetch   ✓      │   │   prefetch   ✗    │
└──────────────────────────────┘   └───────────────────┘
```

My understanding is that the next page might not be mapped, or might not be related to this data at all. Crossing pages makes things more complicated, so this simple prefetcher just doesn't.

### 2. Check how busy the MSHRs are

MSHRs track memory requests that are still in progress. Before each prefetch the code looks at how full they are:

```text
MSHR less than half full   → prefetch into L1
MSHR half full or more     → prefetch into L2
```

The reason is cache pollution. L1 is small, and if we stuff it with speculative data that might never get used, we can push out data that actually matters. When things are busy, it's safer to put prefetches in L2, which has more room.

---

## How the LRU part works

Whenever a tracker is used:

- its `lru` is set to 0 (freshest)
- every tracker that was fresher than it moves up by 1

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

## The other functions

| Function | What it does |
|----------|--------------|
| `l1d_prefetcher_initialize()` | Prints a startup message and gives the trackers starting LRU values 0 to 23 |
| `l1d_prefetcher_cache_fill()` | Does nothing. This prefetcher doesn't care about cache fills |
| `l1d_prefetcher_final_stats()` | Prints the CPU number and the degree. That's all |

The simulator also passes in `cache_hit`, `type`, and `critical_ip_flag`, but this code never uses them, so don't worry about them.

---

## Quick glossary

- **IP:** address of the load instruction that made the access
- **Cache line address:** byte address divided by the line size (like 64 B)
- **Stride:** the difference between two consecutive cache line addresses
- **Prefetch degree:** how many prefetches we send at once
- **Prefetch distance:** how far ahead those prefetches reach
- **MSHR:** table of memory requests still in flight
- **LRU:** least recently used, the rule for deciding what to throw out
- **Cache pollution:** useless prefetched data pushing out useful data

---

## Limitations (good for exam answers)

- It only tracks 24 instructions at a time.
- It only uses the low 8 bits of the IP, so two different instructions can map to the same tracker (aliasing).
- It needs the same stride twice before it trusts a pattern, so it starts a bit slowly.
- It never prefetches across a 4 KB page boundary.
- It ignores `cache_hit`, `type`, and `critical_ip_flag`.
- The final stats are minimal. There's no accuracy, coverage, lateness, or pollution measurement, even though those are the usual ways to judge a prefetcher.

---

## If I only remember one thing

The **IP** tells you *which instruction* is making the accesses. The **last address** tells you *where it was*. The **stride** tells you *how far it moved*. If it makes the same move twice, the prefetcher bets it'll do it again, and fetches ahead.

That's what makes this IP-stride prefetching and not just watching the global stream of addresses.
