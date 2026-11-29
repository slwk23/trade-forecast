"""Time-aware split. Never split randomly: that would leak the future."""

import pandas as pd

from src.common import add_months


def assign_split(meta, train_end, val_end, max_h, train_start=None):
    """Label each example (one series at one forecast origin) as train, val or test.

    An example joins train or val only if ALL its target months fall inside that
    block, so no target month is shared between blocks.
    """
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    last_target = add_months(meta["origin"], max_h)
    split = pd.Series("unused", index=meta.index)
    split[last_target <= train_end] = "train"
    split[(meta["origin"] >= train_end) & (last_target <= val_end)] = "val"
    split[meta["origin"] >= val_end] = "test"
    if train_start:
        too_old = (split == "train") & (meta["origin"] < pd.Timestamp(train_start))
        split[too_old] = "unused"
    return split
