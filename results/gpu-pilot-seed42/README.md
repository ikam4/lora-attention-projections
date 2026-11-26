# GPU pilot, seed 42

The baseline and Q+V runs used the training and data code from commit
[`77469f7`](https://github.com/ikam4/lora-attention-projections/commit/77469f7580ba63e45251052a2eee3c3fc10db8f2)
on one Tesla T4 in Kaggle. Both used AMP FP16, two epochs, an effective batch
size of 32 (microbatch size 8), and the same 8,000 training and 2,000 internal
validation examples.

| Variant | Best internal validation accuracy | Training and validation time | Peak CUDA allocation | Trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 80.15% | 89.87 s | 1.88 GiB | 1,792 |
| Q+V | 91.70% | 272.44 s | 3.07 GiB | 542,464 |

Each run has a `metrics.json` and `splits.json` copied from the Kaggle output.
Both best checkpoints are in the original run archive. The official SST-2
validation split is reserved for final evaluation.
