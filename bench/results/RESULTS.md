| rate (req/s) | system | throughput (tok/s) | e2e p50 (s) | e2e p99 (s) | TTFT p50 (s) | norm. latency (s/tok) | avg batch | KV: token states | KV: reserved | KV: internal frag | KV: unused | util. of allocated | preemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all at t=0 | static+contiguous | 236.9 | 9.24 | 18.17 | 7.72 | 0.146 | 5.0 | 25.1% | 16.6% | 58.3% | 0.0% | 25.1% | 0 |
| all at t=0 | paged+continuous | 449.7 | 5.08 | 9.55 | 0.11 | 0.060 | 13.2 | 65.9% | 0.0% | 4.8% | 29.3% | 93.5% | 34 |
| 2 | static+contiguous | 162.3 | 4.16 | 8.26 | 2.05 | 0.055 | 2.6 | 12.6% | 8.4% | 29.5% | 49.5% | 29.3% | 0 |
| 2 | paged+continuous | 207.5 | 1.39 | 2.97 | 0.01 | 0.014 | 2.9 | 14.0% | 0.0% | 1.0% | 84.9% | 92.2% | 0 |
