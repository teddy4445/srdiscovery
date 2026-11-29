"""scikit-learn estimator: SR inside a standard model-selection loop."""

import numpy as np

from srdiscovery.sklearn import SymbolicRegressor

rng = np.random.default_rng(3)
X = rng.uniform(0.5, 2.0, (200, 2))
y = 3.0 * X[:, 0] / X[:, 1]

est = SymbolicRegressor(budget={"max_generations": 15, "population_size": 100},
                        grammar={"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 1}},
                        feature_names=["force", "area"], random_state=0)
est.fit(X[:150], y[:150])
print("equation:", est.equation_)
print("held-out R2:", round(est.score(X[150:], y[150:]), 4))

try:
    from sklearn.model_selection import cross_val_score
except ImportError:
    print("(install scikit-learn for cross_val_score / GridSearchCV)")
else:
    print("3-fold R2:", cross_val_score(est, X, y, cv=3).round(3))
