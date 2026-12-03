# <id> — <title>

| | |
|---|---|
| Track | e / a / b / c |
| Status | planned · running · done · dropped |
| Config | `configs/<id>_*.yaml` |
| Data | manifest `personal_v1` (hash …), split `personal_test_v1` |
| W&B | group `<id>` → <link> |
| Report | `docs/report/include/<chapter>.tex`, section … |

## Goal
What question does this answer? What result would change what we do next?

## Setup
Method, parameters, preprocessing, where it ran (local / GPUhub) and how long it took.

## Results
Mean ± std over 5 folds (never the holdout, unless this is the `--final` run).

| Run | Acc | Bal. acc | Recall Sunny | Recall Nui | AUC | Acc @ 90 % coverage |
|---|---|---|---|---|---|---|

## Conclusion
What we learned, what surprised us, and what comes next.
