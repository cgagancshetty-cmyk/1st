"""Build demo/index.html: trains the model, then puts its settings in the page.

python demo/build.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from infodiff.events import make_events  # noqa: E402
from infodiff.model import DiffusionModel  # noqa: E402


def trained():
    return DiffusionModel().fit(make_events(400, np.random.default_rng(7), "slow"))


def settings(model):
    return dict(prior=np.round(model.log_prior * 100).astype(int).tolist(),
                tau2=round(model.tau2, 5), r=model.r)


if __name__ == "__main__":
    page = (HERE / "template.html").read_text()
    data = json.dumps(settings(trained()), separators=(",", ":"))
    (HERE / "index.html").write_text(page.replace("/*SETTINGS*/null", data))
