# Week 6: First Policies: ACT Trained on Two Datasets

Train ACT twice with lerobot's stock defaults. The first policy learns from `pusht_sim`, the dataset Week 3 generated. The second learns from `hbseong/record-pick-and-place-so101`, a community recording of a real arm. Each dataset allows a different check. The simulator can drive the PushT policy, so `lerobot-eval` rolls it out. No simulator matches the SO-101 arm, so the notebook scores predicted actions on episodes the model never saw. The two outcomes point in opposite directions, and the Week 5 quality score called both outcomes before any GPU ran.

## What you need

- Linux with an NVIDIA GPU for the training runs. The measured runs used a DGX Spark (GB10).
- A Mac runs the shortened eval cells on MPS. The notebook ships with `MAX = 256` samples per row for that path.
- [uv](https://docs.astral.sh/uv/)
- [Claude Code](https://claude.com/claude-code)
- Disk for the cached datasets (about 3 GB) plus about 2 GB for the two checkpoint folders

No robot needed.

## Setup

In your projects folder, start Claude Code and paste this prompt:

```
Clone https://github.com/snudurupati/physical-ai-data-architect into ~/Projects/paida-wk06.
Check out the tag week-06.
Run uv sync to build the environment from the lockfile.
Download the community dataset this week trains on:
  uv run python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('hbseong/record-pick-and-place-so101')"
Do not change any files in the repo.
```

`pusht_sim` is not on the Hub. It is the dataset Week 3 generates. Rebuild it with `weeks/week-03/notebooks/sim_pushT.ipynb` (about 436 s for the random half, about 89 minutes for the diffusion half). The training commands need all 1,050 episodes.

The notebook does not train. Section 3 prints the two `lerobot-train` commands, and you run them yourself on a GPU box. `weeks/week-06/logs/` holds the logs of the real Spark runs, and the notebook reads those files.

## Run it

Open `notebooks/01_act_training_eval.ipynb` in VS Code. Pick the `.venv` kernel. Set `DEVICE` to `"cuda"` on the GPU box or `"mps"` on a Mac. Run top to bottom. The notebook follows six steps:

1. Print the trained model's shapes from the checkpoint config: the ResNet backbone, the decoder slot matrix, the action head.
2. Load both datasets and show chunk loading through `delta_timestamps`.
3. Print the two training commands and the stats table copied from the logs.
4. Parse the committed logs and plot both loss curves.
5. Print the `lerobot-eval` rollout command for PushT, then score seen and unseen SO-101 actions with one function.
6. Print the verdicts table and the two takeaways.

## Expected outputs

- A freshly initialized ACT prints the same shapes as the trained checkpoint: backbone output `(1, 512, 7, 7)` per camera, 49 vectors, `decoder_pos_embed` `(100, 512)`, action head `Linear(6, 512)`. Shapes prove nothing. The loss curves prove training.
- PushT, 50,000 steps, 48 minutes: loss 8.543 to 0.729.
- PushT rollout, 50 episodes: `pc_success` 0.0, `avg_max_reward` 0.065. The success rule at `gym_pusht/envs/pusht.py:181` requires coverage above 0.95.
- PushT warm start, 70,000 extra steps from the first checkpoint: loss 0.737 to 0.727, `avg_max_reward` 0.066.
- SO-101, 21,000 steps, 91 minutes: loss 9.963 to 0.144.
- SO-101 held-out action error (mean absolute error per element, normalized units): 0.264 on 3,000 seen samples, 0.251 on 8,834 unseen samples from episodes 169 to 187. No gap.

## Finding

The Week 5 quality score predicted both outcomes before training. The pool that failed the rollout (0 of 50) carries a median score of 60.0: 1,000 of its 1,050 episodes come from a random policy. The pool that generalized carries a median score of 98.28. Extra compute changed nothing: 70,000 more steps on the same bad data bought 0.010 of loss and 0.001 of reward.

## Notes

- `checkpoints/` is gitignored. The committed `logs/` and `results/` files are the record of the real runs.
- The GPU utilization row of the stats table stays a placeholder. Fill it from `nvidia-smi` during a run.
- Two eval details make the SO-101 numbers mean something, stated in section 5: pass every batch through the normalizer saved with the checkpoint, and run in eval mode so the model draws `z` from the prior, the way it will on the robot.
- The `eval_so101_holdout.py` script is the standalone version of the section 5 cells. It writes `results/so101_holdout.json`.
- The quality medians (60.0, 98.28) come from `weeks/week-05/results/pusht_sim.json` and `weeks/week-05/results/record-pick-and-place-so101.json`.
- Next week: the curation experiment. Drop the bottom 30% of `pusht_sim` by quality score, retrain ACT, and compare against 0 of 50.
