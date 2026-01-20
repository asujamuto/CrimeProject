import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def scale(x_train_imp: pd.DataFrame, x_test_imp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_imp)
    x_test_scaled = scaler.transform(x_test_imp)

    return x_train_scaled, x_test_scaled

def mlp(x_train_scaled, y_train, x_test_scaled, y_test) -> None:
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=1e-3,
        early_stopping=True,
        max_iter=2000,
        random_state=42
    )

    mlp_model.fit(x_train_scaled, y_train)

    y_pred = mlp_model.predict(x_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("MLP results:")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)
