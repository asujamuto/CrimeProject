import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def linear_regression(x_train, y_train, x_test, y_test) -> None:
    model = LinearRegression(fit_intercept=True)

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Linear Regression results:")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)
