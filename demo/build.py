"""Build the simulator (demo/index.html) and the website (docs/index.html).

Trains the model and puts its settings in both pages. The website reuses the
simulator's own parts from template.html, so there is only one copy to edit.

python demo/build.py
"""
import csv
import json
import re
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


def between(text, start, end):
    return text[text.index(start) + len(start):text.index(end)]


def website(page):
    site = (HERE / "site.html").read_text()
    script = between(page, "<script>", "</script>")
    script = re.sub(r"/\*BARS\*/.*?/\*/BARS\*/", "", script, flags=re.S)
    with open(HERE.parent / "results" / "daily_drift_path.csv") as f:
        path = [[float(r["change"]), float(r["low"]), float(r["high"])]
                for r in csv.DictReader(f)]
    posts = (HERE.parent / "results" / "real_spread_examples.json").read_text()
    for mark, part in (("/*SIM-CSS*/", between(page, "/*SIM*/", "/*/SIM*/")),
                       ("<!--SIM-HTML-->", between(page, "<!--SIM-->", "<!--/SIM-->")),
                       ("<!--SET-HTML-->", between(page, "<!--SET-->", "<!--/SET-->")),
                       ("/*SIM-JS*/", script), ("/*PATH*/null", json.dumps(path)),
                       ("/*POSTS*/null", posts)):
        if site.count(mark) != 1:
            raise ValueError(f"site.html needs exactly one {mark}")
        site = site.replace(mark, part)
    return site


if __name__ == "__main__":
    page = (HERE / "template.html").read_text()
    data = json.dumps(settings(trained()), separators=(",", ":"))
    page = page.replace("/*SETTINGS*/null", data)
    (HERE / "index.html").write_text(page)
    (HERE.parent / "docs" / "index.html").write_text(website(page))
