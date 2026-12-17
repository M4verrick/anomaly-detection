import pandas as pd
import pytest

from anomaly import data


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    """Small synthetic batches (200 normal + 5 x 10 anomalies each) so tests run fast."""
    return data.write_synthetic(tmp_path_factory.mktemp("synthetic"), seed=0, n_normal=200, n_per_class=10)


@pytest.fixture(scope="session")
def dev(synth_dir):
    return data.load_batches(synth_dir, data.DEV_BATCHES)


def frame(rows):
    return pd.DataFrame(rows, columns=["user", "item", "rating"])
