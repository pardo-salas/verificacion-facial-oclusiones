import copy
import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from faceverif.data import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    with open(os.path.join(ROOT, "params.yaml"), encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c = copy.deepcopy(c)
    c["data"]["source"] = "synthetic"
    c["data"]["pairs_per_condition"] = 200
    c["search"]["v2_lbp_regional"] = c["search"]["v2_lbp_regional"][:2]   # CI rápido
    return c


@pytest.fixture(scope="session")
def synth():
    return make_synthetic(n_ids=30, per_id=8, seed=3)
