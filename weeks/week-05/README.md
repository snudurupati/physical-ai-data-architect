# Week 5: Episode Quality Scoring

Give every episode one quality score from 0 to 100. The score reads only the action and timing columns, never the success flag. A trainer sorts episodes by the score and trains the policy on the high-scoring episodes. Week 7 uses the score to build its curated training set.

## What you need

- macOS or Linux
- [uv](https://docs.astral.sh/uv/)
- Java 17+ for PySpark. On this Mac: `export JAVA_HOME=/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home` before launching VS Code.
- [Claude Code](https://claude.com/claude-code)
- Disk space for three cached datasets (about 2 GB with the SO-101 videos)

No robot needed. No GPU needed.

## Setup

In your projects folder, start Claude Code and paste this prompt:

```
Clone https://github.com/snudurupati/physical-ai-data-architect into ~/Projects/paida-wk05.
Check out the tag week-05.
Run uv sync to build the environment from the lockfile.
Download the two community datasets this week profiles:
  uv run python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('hbseong/record-pick-and-place-so101')"
  uv run python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('jackvial/so101_pickplace_success_120_v2')"
Do not change any files in the repo.
```

`pusht_sim` is not on the Hub. It is the dataset Week 3 generates. Rebuild it with `weeks/week-03/notebooks/sim_pushT.ipynb` (about 436 s for the random half, about 89 minutes for the diffusion half), or skip the `pusht_sim` cells and run only the SO-101 checks.

## Run it

Open `notebooks/01_quality_scores.ipynb` in VS Code. Pick the `.venv` kernel. Run top to bottom.

The notebook follows six steps:

1. Start Spark and load the three datasets with `paida/quality/metrics.py`.
2. Print the six per-episode metrics, grouped by task and by dataset.
3. Compute the quality score in `paida/quality/score.py`: three components, weights 0.30 idle, 0.40 smooth, 0.30 integrity.
4. Run the pass test on `pusht_sim`.
5. Run the idle check on `record-pick-and-place-so101`.
6. Write one summary JSON per dataset to `results/`.

## The six metrics

- `idle_frac`: share of frames (after the first) whose action equals the previous action on every dimension.
- `jerk`: mean absolute second difference of the action, `action[t] - 2*action[t-1] + action[t-2]`. Smooth commands score low.
- `jerk_norm`: jerk divided by the dataset action range, so PushT pixels and SO-101 degrees compare.
- `path_len`: sum of the distance between consecutive action vectors.
- `timestamp_mismatch_frames` and `dropped_frames`: the timing checks.
- `success`: the outcome column, `is_success` in `pusht_sim`. The score never reads it; the pass test does.

## Expected outputs

- Pass test: all 36 flagged episodes sit in the top 50 by quality score. The lowest flagged score measures 91.48; the highest random-policy score measures 60.00.
- Median quality score by task on `pusht_sim`: diffusion 94.3, random policy 60.0.
- Idle check: episodes 5, 6, 9, 10, 55 are the only episodes with `idle_frac` equal to 1.0, and they sit at the bottom of the `record-pick-and-place-so101` ranking.
- Episode 3 of `record-pick-and-place-so101` sits next to them at `idle_frac` 0.995. Inspect it in Rerun before training on it.
- Timestamp mismatches and dropped frames: 0 on all three datasets. The LeRobot writer computes `timestamp = frame_index / fps` at write time, so it cannot produce a mismatch without breaking its own arithmetic. These two checks earn their keep in Week 8, on real Yantra recordings.

## Finding

Two action columns separate a good demonstration from a bad one without any label: stillness and smoothness. The random-policy episodes change their target pixel every frame (median `jerk_norm` 0.809 against 0.007 for the diffusion episodes), and the frozen SO-101 recordings repeat one action for their whole length. The score needs no success flag to find both failure modes, which is what Week 7 needs: community datasets carry no success column, but they do carry actions.

## Notes

- The score is deliberately label-free. `paida/quality/score.py` holds the weights; change them there, never in a notebook.
- `results/` keeps one JSON per dataset, written by the notebook's summary cell. The comparison cell loads the folder.
- The score is dataset-relative through `jerk_norm`; compare scores within one dataset, not across datasets.
- Next week: first policy. Train ACT on the sim data and measure a baseline success rate.
