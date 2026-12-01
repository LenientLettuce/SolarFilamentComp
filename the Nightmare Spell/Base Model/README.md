# SPINE base and size experts

The local smoke runs exercised the base and expert training paths. In the November 30 run, the small expert completed its initial fit, and the large expert was stopped after epoch 1. The expert continuations were canceled. The selected weights are used by the [final Nightmare Spell inference run](../README.md).

| Run | Expert | Stage | Status | Epoch | Validation IoU | Global IoU |
| --- | --- | --- | --- | --- | --- | --- |
| local_run_20261130 | small | first_2h | Recorded | 6 | 0.460558 | 0.467396 |
| local_run_20261130 | large | first_2h | stopped_by_request | 1 | 0.478202 | 0.546406 |
| local_smoke_02 | small | Fit | Recorded | 1 | 0.030555 | 0.027971 |
| local_smoke_02 | large | Fit | Recorded | 1 | 0.081517 | 0.076635 |
| local_smoke_03 | small | Fit | Recorded | 1 | 0.367999 | 0.413653 |
| local_smoke_03 | large | Fit | Recorded | 1 | 0.435198 | 0.368274 |
| local_smoke_expert_stages | small | first_2h | Recorded | 1 | 0.118774 | 0.136467 |
| local_smoke_expert_stages | small | next_3h | Recorded | 2 | 0.547776 | 0.535436 |
| local_smoke_expert_stages | large | first_2h | Recorded | 1 | 0.361049 | 0.19235 |
| local_smoke_expert_stages | large | next_3h | Recorded | 2 | 0.497978 | 0.35663 |

See the [training notebook](../train%20base.ipynb) for the training code.
