"""Score the trained SO-101 ACT policy on the 19 held-out episodes.

The training command used episodes 0-168. This script loads the last
checkpoint and predicts actions for episodes 169-187, which the model
never saw. It prints the masked L1 loss and MSE against the recorded
actions. Compare the L1 number to the final training loss 0.144.
A similar value means the policy generalized. A much larger value
means the policy memorized the training episodes.

Run from the repo root on the DGX Spark:
    .venv/bin/python weeks/week-06/eval_so101_holdout.py
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

CKPT = "weeks/week-06/checkpoints/act_so101/checkpoints/last/pretrained_model"
REPO_ID = "hbseong/record-pick-and-place-so101"
HOLDOUT = list(range(169, 188))
FPS = 30.0
CHUNK = 100
BATCH_SIZE = 8
NUM_WORKERS = 4
SEED = 1000
TRAIN_SAMPLE = 3000
OUT_JSON = "weeks/week-06/results/so101_holdout.json"


def score(policy, preprocessor, dataset, label):
    """Predict actions in eval mode and return masked L1 and MSE per element.

    The preprocessor is the normalizer saved with the checkpoint. Training
    compared model output to normalized actions, so scoring runs each
    batch through it first. Units of both numbers: normalized actions,
    the same space as the training loss 0.144.

    Eval mode draws the VAE latent z from the prior, the deployment path.
    policy.model is called directly because policy.forward divides on the
    VAE outputs, which eval mode sets to None.
    """
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )
    sq_sum = 0.0
    abs_sum = 0.0
    counted = 0
    with torch.no_grad():
        for batch in loader:
            batch = preprocessor(batch)
            batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
            batch_with_images = dict(batch)
            batch_with_images["observation.images"] = [
                batch[key] for key in policy.config.image_features
            ]
            actions_hat, _ = policy.model(batch_with_images)
            mask = ~batch["action_is_pad"].unsqueeze(-1)
            err = (batch["action"] - actions_hat) * mask
            sq_sum += err.pow(2).sum().item()
            abs_sum += err.abs().sum().item()
            counted += mask.sum().item() * batch["action"].shape[-1]
    out = {
        f"{label}_samples": len(dataset),
        f"{label}_l1_per_element": abs_sum / counted,
        f"{label}_mse_per_element": sq_sum / counted,
    }
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    torch.manual_seed(SEED)

    policy = ACTPolicy.from_pretrained(CKPT)
    policy.eval().cuda()
    assert policy.config.type == "act"
    assert policy.config.chunk_size == CHUNK

    preprocessor, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=CKPT)

    common = dict(
        repo_id=REPO_ID,
        delta_timestamps={"action": [i / FPS for i in range(CHUNK)]},
    )
    holdout_ds = LeRobotDataset(episodes=HOLDOUT, **common)
    train_ds = LeRobotDataset(episodes=list(range(0, 169)), **common)
    train_sample = torch.utils.data.Subset(train_ds, range(TRAIN_SAMPLE))
    print(f"held-out samples: {len(holdout_ds)}  episodes: {HOLDOUT[0]}..{HOLDOUT[-1]}")

    result = {
        "repo_id": REPO_ID,
        "checkpoint": CKPT,
        "heldout_episodes": [HOLDOUT[0], HOLDOUT[-1]],
        "train_sample": "first 3000 samples of episodes 0-168",
        "train_log_final_loss_for_reference": 0.144,
    }
    result.update(score(policy, preprocessor, train_sample, "train_sample"))
    result.update(score(policy, preprocessor, holdout_ds, "heldout"))
    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
