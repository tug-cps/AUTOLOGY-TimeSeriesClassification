import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

SCORE_FUNCS = {
    'MSE': mean_squared_error,
    'R2': r2_score,
    'MAE': mean_absolute_error,
    'MAPE': mean_absolute_percentage_error
}

def recurrent_prediction(pipeline, X, y, prediction_horizon, energy_cols, temp_forecast_cols):
    y_pred = {} #dictionary of predicted values corresponding to different prediction horizons
    y_true = {} #dictory containing the associated ground truth

    df_temp_forecast = X[temp_forecast_cols]
    X = X.drop(temp_forecast_cols, axis=1)

    for i in range(prediction_horizon):
        y_pred[i] = []
        y_true[i] = []

    for i in range((X.shape[0]) - prediction_horizon):
        prev_energy_consumption = pd.Series(X.iloc[i][energy_cols], index=energy_cols)
        current_temp_forecast = df_temp_forecast.iloc[i]
        y_temp = 0

        for k in range(prediction_horizon):
            X_input = pd.DataFrame(X.iloc[i+k]).transpose()
            X_input = X.iloc[i+k]

            # add temp forecast for the corresponding hour in the future
            temp_forecast = pd.Series(current_temp_forecast[f'forecast_temp_{k+1}h'], index=['forecast_temp'])
            X_input = pd.concat([X_input, temp_forecast])

            dummy = X_input.copy() # required to avoid chained assignment
            dummy.update(prev_energy_consumption)
            X_input = pd.DataFrame(dummy).transpose()

            y_temp = pipeline.predict(X_input)

            prev_energy_consumption = prev_energy_consumption.shift(periods=1, axis=0)
            prev_energy_consumption.iloc[0] = y_temp

            y_pred[k].append(y_temp)
            y_true[k].append(y.iloc[i+k])

    # plt.plot(y_pred[1], label='y_pred')
    # plt.plot(y_true[1], label='y_true')
    # plt.legend()
    # plt.show()

    return y_pred, y_true