import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
import warnings

warnings.filterwarnings("ignore")

def calculate_hurst(ts):
    if len(ts) < 52:
        return 0.5 
        
    lags = range(2, 50)
    tau = [np.sqrt(np.std(np.subtract(ts[lag:], ts[:-lag]))) for lag in lags]
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0] * 2.0

def get_decomposition(signal):
    if len(signal) < 10:
        raise ValueError("Замало даних для проведення декомпозиції.")

    period = min(200, max(10, len(signal) // 10))
    
    if len(signal) < period * 2:
        period = max(2, len(signal) // 2 - 1)
        
    return seasonal_decompose(signal, model='additive', period=period)

def fractional_difference(series, d, threshold=1e-3):
    weights = [1.0]
    k = 1
    while True:
        w = -weights[-1] / k * (d - k + 1)
        if abs(w) < threshold:
            break
        weights.append(w)
        k += 1
    
    weights = np.array(weights[::-1])
    res = []
    for i in range(len(weights), len(series) + 1):
        res.append(np.dot(series[i - len(weights):i], weights))
    return np.array(res)

def perform_tests(signal):
    adf_res = adfuller(signal)
    is_stationary = adf_res[1] < 0.05
    
    lb_res = acorr_ljungbox(signal, lags=[10], return_df=True)
    p_val = lb_res['lb_pvalue'].values[0]
    is_white_noise = p_val >= 0.05
    
    hurst = calculate_hurst(signal)
    
    return {
        "adf_p": adf_res[1],
        "is_stationary": is_stationary,
        "lb_p": p_val,
        "is_white_noise": is_white_noise,
        "hurst": hurst
    }

def forecast_series(signal, method, hurst_val=0.5, steps=50):
    try:
        if method == "AR":
            try:
                stepwise_model = auto_arima(signal, start_p=1, max_p=3, d=0, m=1,
                                            start_q=0, max_q=0, seasonal=False, 
                                            stepwise=True, approximation=True,
                                            trace=False, error_action='ignore', suppress_warnings=True)
                return stepwise_model.predict(n_periods=steps)
            except Exception:
                from statsmodels.tsa.arima.model import ARIMA as StatARIMA
                return StatARIMA(signal, order=(1, 0, 0)).fit().forecast(steps=steps)
            
        elif method == "MA":
            try:
                stepwise_model = auto_arima(signal, start_p=0, max_p=0, d=0, m=1,
                                            start_q=1, max_q=3, seasonal=False, 
                                            stepwise=True, approximation=True,
                                            trace=False, error_action='ignore', suppress_warnings=True)
                return stepwise_model.predict(n_periods=steps)
            except Exception:
                from statsmodels.tsa.arima.model import ARIMA as StatARIMA
                return StatARIMA(signal, order=(0, 0, 1)).fit().forecast(steps=steps)
            
        elif method == "ARIMA":
            try:
                stepwise_model = auto_arima(signal, start_p=1, max_p=3, d=1, max_d=1,
                                            start_q=1, max_q=3, seasonal=False, 
                                            stepwise=True, approximation=True,
                                            trace=False, error_action='ignore', suppress_warnings=True)
                return stepwise_model.predict(n_periods=steps)
            except Exception:
                from statsmodels.tsa.arima.model import ARIMA as StatARIMA
                return StatARIMA(signal, order=(1, 1, 0)).fit().forecast(steps=steps)
            
        elif method == "ARFIMA":
            try:
                d_fractional = max(-0.499, min(0.499, hurst_val - 0.5))
                frac_signal = fractional_difference(signal, d_fractional)
                stepwise_model = auto_arima(frac_signal, start_p=1, max_p=3, d=0,
                                            start_q=1, max_q=3, seasonal=False, 
                                            stepwise=True, approximation=True,
                                            trace=False, error_action='ignore', suppress_warnings=True)
                frac_forecast = stepwise_model.predict(n_periods=steps)
                return frac_forecast + (signal[-1] - frac_signal[-1])
            except Exception:
                from statsmodels.tsa.arima.model import ARIMA as StatARIMA
                return StatARIMA(signal, order=(1, 0, 0)).fit().forecast(steps=steps)
            
        else:
            raise ValueError("Невідомий метод")
            
    except Exception:
        from statsmodels.tsa.arima.model import ARIMA as StatARIMA
        return StatARIMA(signal, order=(1, 0, 0)).fit().forecast(steps=steps)

def calculate_accuracy(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mean_val = np.mean(y_true)
    
    if mean_val == 0:
        return float('inf')
        
    nrmse = (rmse / abs(mean_val)) * 100 
    return float(nrmse)