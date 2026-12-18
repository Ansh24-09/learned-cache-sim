# Results summary

Hit rate on seed-3 traces (1M accesses each; seed 3 was never used for any tuning decision). `life` is a workload type the model never saw in training.
'gap closed' = (policy - LRU) / (Belady - LRU): the share of the achievable improvement over LRU that the policy captures.

| workload | capacity | LRU | ARC | W-TinyLFU | Learned v1 (off-policy) | **Learned v2 (on-policy)** | Belady | no-foresight ceiling | gap closed: W-TinyLFU | gap closed: **Learned** | Learned - best baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zipf | 1,000 | 0.342 | 0.445 | 0.449 | 0.457 | **0.456** | 0.533 | 0.474 | 56% | **60%** | +0.66 pp |
| zipf | 5,000 | 0.514 | 0.590 | 0.601 | 0.604 | **0.603** | 0.693 | 0.631 | 49% | **50%** | +0.14 pp |
| zipf | 20,000 | 0.702 | 0.733 | 0.745 | 0.743 | **0.743** | 0.832 | 0.788 | 33% | **32%** | -0.22 pp |
| scan | 1,000 | 0.223 | 0.295 | 0.294 | 0.300 | **0.300** | 0.352 | 0.315 | 55% | **59%** | +0.51 pp |
| scan | 5,000 | 0.275 | 0.392 | 0.392 | 0.395 | **0.394** | 0.455 | 0.419 | 65% | **66%** | +0.20 pp |
| scan | 20,000 | 0.396 | 0.473 | 0.472 | 0.480 | **0.479** | 0.535 | 0.523 | 55% | **60%** | +0.63 pp |
| shift | 1,000 | 0.342 | 0.439 | 0.430 | 0.438 | **0.444** | 0.531 | n/a | 47% | **54%** | +0.46 pp |
| shift | 5,000 | 0.512 | 0.570 | 0.552 | 0.565 | **0.573** | 0.687 | n/a | 23% | **35%** | +0.22 pp |
| shift | 20,000 | 0.692 | 0.709 | 0.695 | 0.710 | **0.715** | 0.825 | n/a | 2% | **18%** | +0.66 pp |
| loop | 1,000 | 0.093 | 0.182 | 0.183 | 0.183 | **0.184** | 0.244 | n/a | 60% | **61%** | +0.09 pp |
| loop | 5,000 | 0.170 | 0.267 | 0.524 | 0.477 | **0.489** | 0.573 | n/a | 88% | **79%** | -3.44 pp |
| loop | 20,000 | 0.819 | 0.828 | 0.839 | 0.839 | **0.839** | 0.900 | n/a | 25% | **25%** | -0.03 pp |
| life | 1,000 | 0.167 | 0.251 | 0.196 | 0.232 | **0.234** | 0.403 | n/a | 12% | **29%** | -1.66 pp |
| life | 5,000 | 0.373 | 0.419 | 0.300 | 0.388 | **0.405** | 0.571 | n/a | -37% | **16%** | -1.39 pp |
| life | 20,000 | 0.542 | 0.553 | 0.374 | 0.515 | **0.515** | 0.611 | n/a | -245% | **-40%** | -3.83 pp |

Learned beats the best of {LRU, FIFO, LFU, ARC, W-TinyLFU} in **9 of 15** workload/capacity cells.

## Cost

| workload | capacity | model decision latency per eviction | simulated throughput (M accesses/s) |
|---|---|---|---|
| zipf | 1,000 | 13.6 µs | 0.132 |
| zipf | 5,000 | 14.5 µs | 0.171 |
| zipf | 20,000 | 11.4 µs | 0.360 |
| scan | 1,000 | 12.9 µs | 0.110 |
| scan | 5,000 | 13.5 µs | 0.121 |
| scan | 20,000 | 11.1 µs | 0.177 |
| shift | 1,000 | 12.2 µs | 0.144 |
| shift | 5,000 | 12.7 µs | 0.182 |
| shift | 20,000 | 11.2 µs | 0.327 |
| loop | 1,000 | 10.2 µs | 0.118 |
| loop | 5,000 | 9.5 µs | 0.203 |
| loop | 20,000 | 13.2 µs | 0.514 |
| life | 1,000 | 10.7 µs | 0.120 |
| life | 5,000 | 11.9 µs | 0.139 |
| life | 20,000 | 12.1 µs | 0.173 |

For scale: LRU simulates at ~76 M accesses/s on the same machine. Decision latency is wall-clock on a shared 2-vCPU cloud VM and should be re-measured on your hardware.
