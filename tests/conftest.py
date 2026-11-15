import csv
import json
import os

import numpy as np
import pytest

import spatialmllab as sm

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "reference_v1")


def read_csv(name):
    with open(os.path.join(FIXTURES, f"{name}.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], np.array([[float(v) for v in r] for r in rows[1:]])


def read_json(name):
    with open(os.path.join(FIXTURES, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def close(a, b, rel=1e-9):
    return abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))


@pytest.fixture(scope="session")
def demo():
    return sm.demo_landscape()


@pytest.fixture(scope="session")
def table(demo):
    return demo.table


@pytest.fixture(scope="session")
def pxy(demo):
    return demo.prediction_xy()


@pytest.fixture(autouse=True)
def _scipy_default():
    sm.optional.force_numpy(False)
    yield
    sm.optional.force_numpy(False)
