import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor


def tree_regressor(x_train, y_train, x_test, y_test) -> None:
    model = DecisionTreeRegressor(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=50
    )

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Decision Tree results:")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)
