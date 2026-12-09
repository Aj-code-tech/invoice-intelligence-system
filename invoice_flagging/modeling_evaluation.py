
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    make_scorer,
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_models(X_train_scaled, X_test_scaled, y_train, y_test):

    # Initialize Random Forest
    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )

    # Hyperparameter grid (same as your notebook)
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 4, 5, 6],
        "min_samples_split": [2, 3, 5],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["gini", "entropy"]
    }

    scorer = make_scorer(f1_score)

    # Hyperparameter tuning with 5-fold cross-validation
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train_scaled, y_train)

    # Get best model
    best_model = grid_search.best_estimator_

    # Evaluate best model
    y_pred = best_model.predict(X_test_scaled)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation F1 Score:")
    print(grid_search.best_score_)

    print("\nTest Accuracy:")
    print(accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return best_model, grid_search
