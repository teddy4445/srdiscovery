"""Distillation: turn a black-box teacher into an equation.

``mode="output"`` fits SR to the teacher's (cross-fitted) predictions;
``mode="activation"`` recovers an MLP's hidden units one equation at a time.
"""

import numpy as np

import srdiscovery

rng = np.random.default_rng(1)
X = rng.uniform(-2, 2, (300, 3))
data = {"a": X[:, 0], "b": X[:, 1], "c": X[:, 2],
        "y": X[:, 0] * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.05, 300)}
budget = {"max_generations": 10, "population_size": 80}

out = srdiscovery.distill(data, target="y", teacher="knn", target_mode="cross_fit",
                          budget=budget, seed=0)
print("output distillation    :", out.summary())

act = srdiscovery.distill(data, target="y", mode="activation",
                          teacher_options={"hidden": (4,), "epochs": 60}, budget=budget, seed=0)
print("activation distillation:", act.summary())
