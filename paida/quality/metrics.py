"""Per-episode quality metrics for one LeRobotDataset (PySpark).

Every public helper takes a frame-level Spark DataFrame (one row per frame,
as read from data/*/*.parquet) and returns one row per episode.
episode_metrics() runs all six checks and joins the results.

Units: timestamp columns are seconds since episode start. Actions are in
the units the dataset declares (PushT: pixels, SO-101: joint degrees).
"""

import glob
import json
import os

import pyspark.sql.functions as F
from pyspark.sql.window import Window

# "about zero" for movement comparisons, same constant as the Week 2 profiler.
EPS = 1e-6


def load_frames(spark, repo_id):
    """Read the frame table for one cached dataset. Returns (data_df, fps, n_dims)."""
    root = os.path.expanduser(f"~/.cache/huggingface/lerobot/{repo_id}")
    info = json.load(open(f"{root}/meta/info.json"))
    files = sorted(glob.glob(f"{root}/data/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data parquet under {root}/data")
    data_df = spark.read.parquet(*files)
    n_dims = int(info["features"]["action"]["shape"][0])
    return data_df, float(info["fps"]), n_dims


def _window():
    return Window.partitionBy("episode_index").orderBy("frame_index")


def idle_fraction(data_df, n_dims):
    """Share of frames (after the first) whose action equals the previous action on all dims."""
    a = F.col("action")
    w = _window()
    same_as_prev = F.array_max(F.array(
        [F.abs(a[i] - F.lag(a[i], 1).over(w)) for i in range(n_dims)]
    )) < EPS
    first = F.lag("frame_index", 1).over(w).isNull()
    return (data_df
            .withColumn("same", same_as_prev)
            .withColumn("first", first)
            .groupBy("episode_index")
            .agg(F.count("*").alias("n_frames"),
                 F.sum(F.when(F.col("first"), 0)
                       .when(F.col("same"), 1).otherwise(0)).alias("n_idle_frames"))
            .withColumn("idle_frac",
                        F.when(F.col("n_frames") > 1,
                               F.col("n_idle_frames") / (F.col("n_frames") - 1))
                        .otherwise(F.lit(1.0))))


def action_jerk(data_df, n_dims):
    """Mean over frames of the max absolute second difference of the action.

    The second difference is action[t] - 2*action[t-1] + action[t-2].
    A smooth command has a small second difference. A random walk has a
    large one. Units: action units (pixels for PushT, degrees for SO-101).
    """
    a = F.col("action")
    w = _window()
    d2 = F.array_max(F.array(
        [F.abs(a[i] - 2 * F.lag(a[i], 1).over(w) + F.lag(a[i], 2).over(w))
         for i in range(n_dims)]
    ))
    prev_exists = F.lag("frame_index", 1).over(w).isNotNull()
    return (data_df
            .withColumn("d2", d2)
            .withColumn("prev_exists", prev_exists)
            .groupBy("episode_index")
            .agg(F.mean(F.when(F.col("prev_exists"), F.col("d2"))).alias("jerk")))


def action_path_length(data_df, n_dims):
    """Sum of the distance between consecutive action vectors, per episode."""
    a = F.col("action")
    w = _window()
    step = F.sqrt(sum((a[i] - F.lag(a[i], 1).over(w)) ** 2 for i in range(n_dims)))
    return (data_df
            .withColumn("step", step)
            .groupBy("episode_index")
            .agg(F.sum("step").alias("path_len")))


def timestamp_mismatches(data_df, fps):
    """Frames whose timestamp does not round-trip to frame_index at the declared fps."""
    return (data_df
            .groupBy("episode_index")
            .agg(F.sum(F.when(F.round(F.col("timestamp") * F.lit(fps)).cast("int")
                              != F.col("frame_index"), 1).otherwise(0))
                 .alias("timestamp_mismatch_frames")))


def dropped_frames(data_df):
    """Missing frame_index values per episode: highest index + 1 minus the row count."""
    return (data_df
            .groupBy("episode_index")
            .agg((F.max("frame_index") + 1 - F.count("*")).alias("dropped_frames")))


def success_flag(data_df):
    """Max of the outcome column per episode. Returns None if the dataset has no outcome column."""
    col_name = None
    for candidate in ("is_success", "next.success"):
        if candidate in data_df.columns:
            col_name = candidate
            break
    if col_name is None:
        return None
    c = F.col(f"`{col_name}`")
    return (data_df
            .groupBy("episode_index")
            .agg(F.max(c.cast("int")).alias("success")))


def action_scale(data_df, n_dims):
    """Mean of (max - min) per action dimension across the dataset. Used to
    make jerk comparable between datasets with different action units."""
    a = F.col("action")
    row = data_df.select([F.max(a[i]) - F.min(a[i]) for i in range(n_dims)]).first()
    return sum(row) / len(row)


def episode_metrics(spark, repo_id):
    """Run every check on one dataset. Returns (per-episode pandas DataFrame, meta dict)."""
    data_df, fps, n_dims = load_frames(spark, repo_id)

    m = (data_df.groupBy("episode_index")
         .agg(F.count("*").alias("n_frames"),
              F.first("task_index").alias("task_index"))
         .join(idle_fraction(data_df, n_dims).drop("n_frames"), "episode_index")
         .join(action_jerk(data_df, n_dims), "episode_index")
         .join(action_path_length(data_df, n_dims), "episode_index")
         .join(timestamp_mismatches(data_df, fps), "episode_index")
         .join(dropped_frames(data_df), "episode_index"))

    scale = action_scale(data_df, n_dims)
    if scale <= 0:
        scale = 1.0   # constant-action dataset: keep jerk_norm finite
    m = m.withColumn("jerk_norm", F.col("jerk") / F.lit(scale))

    succ_df = success_flag(data_df)
    has_success = succ_df is not None
    if has_success:
        m = m.join(succ_df, "episode_index")
    else:
        m = m.withColumn("success", F.lit(None).cast("int"))

    m = m.withColumn("success", F.col("success").cast("int"))
    pdf = m.orderBy("episode_index").toPandas()
    meta = {"fps": fps, "action_dims": n_dims, "action_scale": scale,
            "has_success": has_success}
    return pdf, meta
