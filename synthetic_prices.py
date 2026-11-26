"""Generate a clearly synthetic, minute-indexed price series with clustered volatility."""
import numpy as np
import pandas as pd
from pathlib import Path

def generate(path,days=60,seed=42):
    rng=np.random.default_rng(seed);n=days*390
    innovations=rng.normal(size=n);r=np.zeros(n);variance=np.full(n,1e-7)
    for i in range(1,n):
        variance[i]=1e-9+.09*r[i-1]**2+.90*variance[i-1]
        r[i]=np.sqrt(variance[i])*innovations[i]
    t=pd.DatetimeIndex([d+pd.Timedelta(hours=9,minutes=30+j) for d in pd.bdate_range('2020-01-01',periods=days) for j in range(390)])
    df=pd.DataFrame({'Date':t.strftime('%m/%d/%Y'),'Time':t.strftime('%H%M'),'Close':100*np.exp(np.cumsum(r))});path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False)
if __name__=='__main__':generate('data/synthetic_prices.csv')
