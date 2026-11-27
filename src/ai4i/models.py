"""Candidate estimators and the original compact parameter grids."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from .config import SEED

def model_specs():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED), {"model__C": [.1, 1., 10.]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]}),
        "Random Forest": (RandomForestClassifier(n_estimators=150, n_jobs=1, random_state=SEED), {"model__max_depth": [8, None], "model__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), {"model__n_estimators": [80, 100, 150], "model__learning_rate": [.05, .1], "model__max_depth": [2, 3]}),
        "KNN": (KNeighborsClassifier(n_jobs=1), {"model__n_neighbors": [3, 5, 7, 15], "model__weights": ["uniform", "distance"]}),
    }
