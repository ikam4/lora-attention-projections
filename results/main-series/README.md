# Main series on SST-2

Qwen2.5-0.5B was trained on 8,000 examples and evaluated on 2,000 internal validation
examples after each of two epochs. The 15 runs used seeds 42, 43, and 44, one Tesla T4
per run, AMP FP16, and an effective batch size of 32. The two seed-42 runs from
the [GPU pilot](../gpu-pilot-seed42) were reused. The best checkpoint from each run
was scored on all 872 examples of the official SST-2 validation split.

| Variant | Accuracy (%) | Sample SD (pp) | Trainable parameters | Mean training + internal validation (s) | Peak CUDA allocation (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 81.38 | 1.83 | 1,792 | 86.95 | 1.88 |
| Q | 89.83 | 0.57 | 345,856 | 219.93 | 3.04 |
| V | 91.59 | 0.35 | 198,400 | 229.30 | 3.04 |
| Q+V | 92.24 | 0.43 | 542,464 | 262.08 | 3.07 |
| Q+K+V+O | 92.32 | 0.30 | 1,083,136 | 328.78 | 3.14 |

Accuracy is averaged across the three seeds. Peak CUDA allocation is the largest
recorded value across those seeds.

Q+V gained 10.86 percentage points over the baseline. Adding K and O improved
mean accuracy by 0.08 percentage points and increased mean training and internal
validation time by about 25%. Q+V scored higher at seed 44. V alone came within
0.65 percentage points of Q+V with about 37% of its trainable parameters.

[Per-run results](per_run.csv) and the [summary](summary.json) come from the final
output archive. Each checkpoint is in that archive under `runs/<variant>-<seed>`.

## Reproduce

Install the CUDA environment described in the [project README](../../README.md).
With the original `lora_gpu_pilot_results.zip` and a Tesla T4, run:

```bash
python run_series.py --pilot /path/to/lora_gpu_pilot_results.zip --output runs/main-series
```

The script imports the two pilot checkpoints, reuses validated completed runs
from the output directory, trains the missing configurations, and evaluates all
15 checkpoints on the official validation split.
