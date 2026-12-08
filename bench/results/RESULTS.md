| rate (req/s) | system | throughput (tok/s) | e2e p50 (s) | e2e p99 (s) | TTFT p50 (s) | norm. latency (s/tok) | avg batch | KV: token states | KV: reserved | KV: internal frag | KV: unused | util. of allocated | preemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all at t=0 | static+contiguous | 26.8 | 101.70 | 160.35 | 97.74 | 1.419 | 5.0 | 25.1% | 16.6% | 58.3% | 0.0% | 25.1% | 0 |
| all at t=0 | paged+continuous | 52.6 | 45.75 | 81.58 | 0.84 | 0.541 | 13.2 | 65.9% | 0.0% | 4.8% | 29.3% | 93.5% | 34 |
| 2 | static+contiguous | 14.5 | 131.24 | 265.00 | 92.40 | 1.793 | 4.1 | 20.0% | 13.4% | 57.6% | 9.0% | 23.1% | 0 |
| 2 | paged+continuous | 28.0 | 83.20 | 128.66 | 0.40 | 0.907 | 10.9 | 53.4% | 0.0% | 4.0% | 42.6% | 92.9% | 25 |
