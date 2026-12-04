import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from illiquid.data import simulate  # noqa: E402
from illiquid.engine import ValuationEngine  # noqa: E402


@pytest.fixture(scope="session")
def market():
    return simulate(seed=3, n_issuers=40, n_days=200, trades_per_day=40)


@pytest.fixture(scope="session")
def engine(market):
    return ValuationEngine().fit(market)
