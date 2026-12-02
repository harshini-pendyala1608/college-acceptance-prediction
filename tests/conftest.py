"""Trains the models once per test session into a temporary folder (never touches ./models)."""
import os
import tempfile

os.environ["MODEL_DIR"] = tempfile.mkdtemp(prefix="admission-models-")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def trained():
    from admission import predict
    from admission.train import run
    metrics = run(verbose=False)
    predict.clear_cache()
    return metrics
