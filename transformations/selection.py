import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor


def clean_and_impute(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.iloc[:, 0]
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0]

    x_train = x_train.apply(pd.to_numeric, errors="coerce")
    x_test = x_test.apply(pd.to_numeric, errors="coerce")

    x_train = x_train.dropna(axis=1, how="all")

    selected_features = x_train.columns

    x_train_sel = x_train.loc[:, selected_features].copy()
    x_test_sel = x_test.reindex(columns=selected_features).copy()

    mask_train = pd.to_numeric(y_train, errors="coerce").notna()
    mask_test = pd.to_numeric(y_test, errors="coerce").notna()

    x_train_sel = x_train_sel.loc[mask_train].reset_index(drop=True)
    y_train_clean = pd.to_numeric(y_train.loc[mask_train], errors="coerce").astype(float).reset_index(drop=True)

    x_test_sel = x_test_sel.loc[mask_test].reset_index(drop=True)
    y_test_clean = pd.to_numeric(y_test.loc[mask_test], errors="coerce").astype(float).reset_index(drop=True)

    imputer = SimpleImputer(strategy="median")
    imputer.fit(x_train_sel)

    x_train_imp = pd.DataFrame(imputer.transform(x_train_sel), columns=selected_features).reset_index(drop=True)
    x_test_imp = pd.DataFrame(imputer.transform(x_test_sel), columns=selected_features).reset_index(drop=True)

    return x_train_imp, x_test_imp, y_train_clean, y_test_clean


def selection(x_imp: pd.DataFrame, y: pd.Series, k: int = 10) -> list:
    selector = SelectKBest(score_func=f_regression, k=min(k, x_imp.shape[1]))
    selector.fit(x_imp, y)

    mask = selector.get_support()
    selected = x_imp.columns[mask].tolist()
    scores = selector.scores_[mask]

    sorted_feats = sorted(zip(selected, scores), key=lambda x: x[1], reverse=True)

    return sorted_feats

def selection_gini(x_imp: pd.DataFrame, y: pd.Series, k: int = 10) -> list:
    model = DecisionTreeRegressor(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=50
    )

    model.fit(x_imp, y)

    importances = model.feature_importances_
    features = x_imp.columns

    feats_scores = list(zip(features, importances))

    sorted_feats = sorted(feats_scores, key=lambda x: x[1], reverse=True)

    return sorted_feats[:k]


def plot(sorted_feats: list, func: str) -> None:
    names = [f[0] for f in sorted_feats]
    values = [f[1] for f in sorted_feats]

    plt.figure()
    plt.barh(names, values)
    plt.xlabel(func)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
