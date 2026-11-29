"""Combine per-episode quality metrics into one quality score (0 to 100).

The score uses three groups. It deliberately excludes the success flag, so
the pass test on pusht_sim measures real separation: the action and timing
metrics alone must rank the simulator-flagged successes on top.

Component scores (each 0 to 100):
  idle      100 while idle_frac <= IDLE_OK, 0 at or above IDLE_BAD, linear between.
  smooth    100 when jerk_norm is 0, 0 at or above JERK_BAD, linear between.
            jerk_norm is jerk divided by the dataset action scale, so PushT
            (pixels) and SO-101 (degrees) are comparable.
  integrity 100 when timestamp_mismatch_frames and dropped_frames are both 0,
            otherwise 100 * (1 - bad_frames / n_frames).

Weights are the constants below. Change them here, never in a notebook.
"""

W_IDLE = 0.30
W_SMOOTH = 0.40
W_INTEGRITY = 0.30

IDLE_OK = 0.50    # idle_frac at or below this: no penalty
IDLE_BAD = 0.95   # idle_frac at or above this: score 0
JERK_BAD = 0.05   # jerk_norm at or above this fraction of the action range: score 0

COMPONENTS = ["idle_score", "smooth_score", "integrity_score"]


def idle_score(pdf):
    """Linear penalty between IDLE_OK and IDLE_BAD."""
    x = (pdf["idle_frac"] - IDLE_OK) / (IDLE_BAD - IDLE_OK)
    return (1.0 - x.clip(0.0, 1.0)) * 100.0


def smooth_score(pdf):
    """Linear penalty from 0 to JERK_BAD on jerk_norm."""
    return (1.0 - (pdf["jerk_norm"] / JERK_BAD).clip(0.0, 1.0)) * 100.0


def integrity_score(pdf):
    """Full marks when timing checks found no bad frames."""
    bad = pdf["timestamp_mismatch_frames"] + pdf["dropped_frames"]
    return (1.0 - (bad / pdf["n_frames"]).clip(0.0, 1.0)) * 100.0


def combined_score(pdf):
    """Add the three component scores and the weighted quality score to a copy.

    Input: the per-episode pandas DataFrame from metrics.episode_metrics.
    Output: a new DataFrame with idle_score, smooth_score, integrity_score
    and quality_score (0 to 100) added.
    """
    out = pdf.copy()
    out["idle_score"] = idle_score(out)
    out["smooth_score"] = smooth_score(out)
    out["integrity_score"] = integrity_score(out)
    out["quality_score"] = (W_IDLE * out["idle_score"]
                            + W_SMOOTH * out["smooth_score"]
                            + W_INTEGRITY * out["integrity_score"])
    return out
