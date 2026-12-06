# Experiment detail files

One `.txt` per experiment in `experiments/<task>/<ID>.txt`; the summary row lives in `../EXPERIMENTS.md`.
Copy the template below for a new experiment.

```
ID:            <TASK>-NNN
Date:          YYYY-MM-DD
Task:          <task name>
Server / job:  <DGX|PERUN> job <id>, <GPU>, <CPU>, <RAM>, time limit <..>, runtime <..>
Status:        finished | failed (<reason>) | cancelled (<reason>)

GOAL
  What question this experiment answers.

DATA
  Dataset, version, split (file), sizes of train/val/test, preprocessing, input size / clip length.

MODEL
  Encoder (name, size, weights, frozen / which blocks trained), decoder (type, params), output.

TRAINING
  Loss, optimizer, lr (decoder / encoder), schedule, weight decay, epochs, batch size,
  augmentations, precision, seed, initialisation (e.g. from <ID>), model selection rule.

RESULTS (final, best checkpoint)
  Best epoch, macro metrics on val and test, per-class table on test.

CONCLUSIONS
  What we learned, problems, next steps.

ARTIFACTS
  Server paths: output dir (checkpoints, metrics.json, predicted masks), log files.
  Local copy of metrics: outputs/...
```
