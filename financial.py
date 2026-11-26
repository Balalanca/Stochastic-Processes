"""Price fluctuation, detrending, diffusion and recurrence analysis."""
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from walks import scaling_fit


def load_prices(path):
    df = pd.read_csv(path).dropna(subset=['Close','Date','Time']).copy()
    raw_time = pd.to_numeric(df.Time, errors='raise')
    if not np.isfinite(raw_time).all() or (raw_time % 1 != 0).any():
        raise ValueError('Time must contain integral HHMM values')
    time = raw_time.astype(int).astype(str).str.zfill(4)
    df['timestamp'] = pd.to_datetime(df.Date.astype(str)+' '+time,format='%m/%d/%Y %H%M',errors='raise')
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['Close'] = pd.to_numeric(df.Close, errors='raise')
    if df.timestamp.duplicated().any():
        raise ValueError('duplicate timestamps')
    if not np.isfinite(df.Close).all() or (df.Close<=0).any() or len(df)<3:
        raise ValueError('at least three finite positive prices required')
    return df


def segment_ids(df):
    t = df.timestamp.to_numpy(dtype='datetime64[m]')
    return np.r_[0,np.cumsum(np.diff(t)!=np.timedelta64(1,'m'))]


def increments(signal, segments=None):
    differences = np.diff(signal)
    return differences if segments is None else differences[segments[1:]==segments[:-1]]


def distribution_summary(values):
    values = np.asarray(values)
    if len(values)<2:
        raise ValueError('insufficient increments')
    mu, sigma = norm.fit(values)
    return dict(mean=float(mu),std=float(sigma),skewness=float(skew(values)) if sigma else None,
                excess_kurtosis=float(kurtosis(values)) if sigma else None)


def detrend(signal, time=None):
    signal = np.asarray(signal,dtype=float)
    t = np.arange(len(signal),dtype=float) if time is None else np.asarray(time,dtype=float)
    a,b = np.polyfit(t,signal,1)
    trend = a*t+b
    return signal-trend,trend,float(a),float(b)


def signal_msd(signal,lags,segments=None):
    signal = np.asarray(signal,dtype=float)
    result = []
    for lag in lags:
        if int(lag)!=lag or lag<=0 or lag>=len(signal):
            raise ValueError('invalid lag')
        lag = int(lag)
        delta = signal[lag:]-signal[:-lag]
        if segments is not None:
            delta = delta[segments[lag:]==segments[:-lag]]
        result.append((lag,len(delta),np.mean(delta**2) if len(delta) else np.nan))
    return np.asarray(result)


def lag_msd(df,lags):
    return signal_msd(np.log(df.Close.to_numpy()),lags,segment_ids(df))


def msd_analysis(df,max_lag=500,mode='observations'):
    """Observation lags reproduce the historical method; minute lags exclude gaps."""
    if mode not in ('observations','minutes'):
        raise ValueError('unknown lag mode')
    z = np.log(df.Close.to_numpy())
    t = np.arange(len(z)) if mode=='observations' else (df.timestamp-df.timestamp.iloc[0]).dt.total_seconds().to_numpy()/60
    segments = None if mode=='observations' else segment_ids(df)
    residual,trend,a,b = detrend(z,t)
    max_lag = min(max_lag,len(z)//4)
    if max_lag<2:
        raise ValueError('insufficient data for scaling fit')
    lags = np.unique(np.geomspace(1,max_lag,100).astype(int))
    raw = signal_msd(z,lags,segments)
    adjusted = signal_msd(residual,lags,segments)
    return dict(log_price=z, residual=residual,trend=trend,slope=a,intercept=b,
                raw=raw,adjusted=adjusted,alpha=scaling_fit(raw[:,0],raw[:,2])[0],
                alpha_detrended=scaling_fit(adjusted[:,0],adjusted[:,2])[0])


def near_origin_visits(signal,eps=.01,include_initial=True):
    """Count observations inside an open tolerance band, not crossing events."""
    if eps<=0 or len(signal)==0:
        raise ValueError('positive tolerance and nonempty signal required')
    x = np.asarray(signal)
    return int(np.sum(np.abs(x[0 if include_initial else 1:]-x[0])<eps))
