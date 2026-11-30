"""Checks any generated split against the shared format.

    DATA_DIR=data/S0 pytest tests/test_sim_format.py

Owner of new scenarios (A): run this before announcing a simulator release.
"""
import os
from pathlib import Path

import pytest

from common.interfaces import load_split_arrays

DATA_DIR = os.environ.get("DATA_DIR")


@pytest.mark.skipif(not DATA_DIR, reason="set DATA_DIR to check a generated dataset")
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_generated_split(split):
    load_split_arrays(Path(DATA_DIR) / f"{split}.npz")
