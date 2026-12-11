import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pmdarima import auto_arima

class StatisticalForecasters:
    def __init__(self, horizon=3):
        self.out_len=horizon
        self.fallback_events=[]

    def _determine_seasonality(self, train_series):
        n = len(train_series)

        try:

            from statsmodels.tsa.stattools import acf
            acf_values = acf(train_series, nlags=min(24, n - 1))

            significant_lags = [i for i in range(1, len(acf_values))
                                if acf_values[i] > 0.5 and i > 0]

            if significant_lags:

                seasonal_lag = significant_lags[0]

                if 3 <= seasonal_lag <= 12:
                    return seasonal_lag
        except:
            pass

        if n >= 24:
            return 12
        elif n >= 18:
            return 6
        elif n >= 12:
            return 4
        elif n >= 6:
            return 3
        else:
            return None

    def calculate_naive_error(self, train_series):
        naive_forecast = train_series[:-1]
        actual = train_series[1:]
        return np.mean(np.abs(naive_forecast - actual))

    def _naive_model(self, train_series, horizon):
        last_value = train_series[-1]
        forecast = np.full(horizon, last_value)

        errors = train_series[1:] - train_series[:-1]
        std = np.std(errors) if len(errors) > 0 else 0.1
        z_score = 1.96

        lower = forecast - z_score * std
        upper = forecast + z_score * std

        return forecast, lower, upper

    def _seasonal_naive_model(self, train_series, horizon, seasonality=None):

        if seasonality is None:
            seasonality = self._determine_seasonality(train_series)

        if seasonality is None or len(train_series) < seasonality:
            return self._naive_model(train_series, horizon)

        seasonal_values = train_series[-seasonality:]
        forecast = np.tile(seasonal_values, int(np.ceil(horizon / seasonality)))[:horizon]

        seasonal_errors = []
        if seasonality is not None and len(train_series) > seasonality:
            for i in range(seasonality, len(train_series)):
                error = train_series[i] - train_series[i - seasonality]
                seasonal_errors.append(error)

        std = np.std(seasonal_errors) if len(seasonal_errors) > 0 else 0.1
        z_score = 1.96

        lower = forecast - z_score * std
        upper = forecast + z_score * std

        return forecast, lower, upper

    def _ets_model(self, train_series):
        try:
            seasonal_periods = self._determine_seasonality(train_series)
            model = None
            forecast = None

            try:
                if seasonal_periods is None or len(train_series) < 2 * seasonal_periods:
                    model = ExponentialSmoothing(
                        train_series,
                        trend='add',
                        damped_trend=True
                    ).fit()
                else:
                    model = ExponentialSmoothing(
                        train_series,
                        seasonal='add',
                        seasonal_periods=seasonal_periods,
                        damped_trend=True
                    ).fit()
            except Exception as e1:
                self.fallback_events.append('_ets_model')

                if seasonal_periods is None or len(train_series) < 2 * seasonal_periods:
                    model = ExponentialSmoothing(
                        train_series,
                        trend='add',
                        damped_trend=False
                    ).fit()
                else:
                    model = ExponentialSmoothing(
                        train_series,
                        seasonal='add',
                        seasonal_periods=seasonal_periods,
                        damped_trend=False
                    ).fit()

            forecast = model.forecast(self.out_len)

            lower, upper = self._calculate_ets_intervals(model, forecast, train_series)

            return forecast, lower, upper

        except Exception as e2:
            self.fallback_events.append('_ets_model')

            naive_forecast, _, _ = self._naive_model(train_series, self.out_len)

            std = np.std(train_series) if len(train_series) > 1 else 0.1
            z_score = 1.96
            lower = naive_forecast - z_score * std
            upper = naive_forecast + z_score * std
            return naive_forecast, lower, upper

    def _calculate_ets_intervals(self, model, forecast, train_series):
        try:

            if hasattr(model, 'prediction_intervals'):
                _, conf_int = model.forecast(self.out_len, return_conf_int=True)
                return conf_int[:, 0], conf_int[:, 1]
        except:
            pass

        try:
            residuals = model.resid
            std = np.std(residuals) if len(residuals) > 0 else 0.1
        except:

            std = np.std(train_series) if len(train_series) > 1 else 0.1

        z_score = 1.96
        lower = forecast - z_score * std
        upper = forecast + z_score * std

        return lower, upper

    def _auto_arima_model(self, train_series):
        try:
            seasonal_periods = self._determine_seasonality(train_series)

            if seasonal_periods is None or len(train_series) < 2 * seasonal_periods:

                try:
                    model = auto_arima(
                        train_series,
                        seasonal=False,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action="ignore"
                    )
                except Exception as e1:
                    self.fallback_events.append('_auto_arima_model')

                    model = auto_arima(
                        train_series,
                        seasonal=False,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action="ignore",
                        max_p=2,
                        max_q=2
                    )
            else:

                try:
                    model = auto_arima(
                        train_series,
                        seasonal=True,
                        m=seasonal_periods,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action="ignore"
                    )
                except Exception as e1:
                    self.fallback_events.append('_auto_arima_model')

                    model = auto_arima(
                        train_series,
                        seasonal=True,
                        m=seasonal_periods,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action="ignore",
                        max_p=1,
                        max_q=1,
                        max_P=1,
                        max_Q=1
                    )

            forecast, conf_int = model.predict(
                n_periods=self.out_len,
                return_conf_int=True
            )
            return forecast, conf_int[:, 0], conf_int[:, 1]

            if conf_int is None or np.any(np.isnan(conf_int)):

                residuals = model.resid()
                std = np.std(residuals) if len(residuals) > 0 else 0.1
                z_score = 1.96
                lower = forecast - z_score * std
                upper = forecast + z_score * std

            return forecast, lower, upper

        except Exception as e2:
            self.fallback_events.append('_auto_arima_model')
            return self._naive_model(train_series, self.out_len)
