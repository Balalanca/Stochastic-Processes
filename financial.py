import numpy as np
import pandas as pd

def load_prices(path):
    df=pd.read_csv(path).dropna(subset=['Close','Date','Time']).copy()
    time=df.Time.astype(float).astype(int).astype(str).str.zfill(4)
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+time,format='%m/%d/%Y %H%M',errors='raise')
    df=df.sort_values('timestamp')
    if df.timestamp.duplicated().any(): raise ValueError('duplicate timestamps')
    if not np.isfinite(df.Close).all() or (df.Close<=0).any(): raise ValueError('invalid prices')
    return df

def lag_msd(df,lags):
    z=np.log(df.Close.to_numpy()); t=df.timestamp.to_numpy(dtype='datetime64[m]')
    # A segment ends at every non-minute gap.
    segments=np.r_[0,np.cumsum(np.diff(t)!=np.timedelta64(1,'m'))]
    result=[]
    for lag in lags:
        if lag<=0 or lag>=len(z): raise ValueError('invalid lag')
        mask=segments[lag:]==segments[:-lag]
        x=(z[lag:]-z[:-lag])[mask]
        result.append((lag,len(x),np.mean(x*x) if len(x) else np.nan))
    return np.array(result)
