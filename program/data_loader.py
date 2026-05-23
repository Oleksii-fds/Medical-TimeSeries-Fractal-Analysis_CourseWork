import os
import pandas as pd
import numpy as np
import mne

def load_biosignal(file_path, max_points=2000):
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.edf':
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        df = raw.to_data_frame()
        raw_signal = df.iloc[:max_points, 1].values
        channel_name = raw.ch_names[0]
        
    elif ext in ['.csv', '.txt']:
        df = pd.read_csv(file_path)
        if df.shape[1] > 1:
            raw_signal = df.iloc[:max_points, 1]
            channel_name = df.columns[1]
        else:
            raw_signal = df.iloc[:max_points, 0]
            channel_name = df.columns[0]
            
    else:
        raise ValueError("Непідтримуваний формат файлу. Оберіть .edf, .csv або .txt")
        
    if isinstance(raw_signal, pd.Series):
        signal = pd.to_numeric(raw_signal, errors='coerce').values
    else:
        signal = pd.to_numeric(pd.Series(raw_signal), errors='coerce').values
        
    signal = signal[~np.isnan(signal)]
    
    if len(signal) == 0:
        raise ValueError("Файл не містить валідних числових даних після фільтрації артефактів.")
        
    return signal, str(channel_name)