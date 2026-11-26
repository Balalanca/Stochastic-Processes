from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from walks import walk,returns,saw_samples
from financial import load_prices,lag_msd

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv');args=p.parse_args()
    out=Path('results');out.mkdir(exist_ok=True);rng=np.random.default_rng(42)
    lengths=np.array([20,100,500,2000,10000]); fig,ax=plt.subplots()
    for d in range(1,5):
        y=[np.mean([returns(walk(n,d,rng)) for _ in range(200)]) for n in lengths]
        ax.semilogx(lengths,y,'o-',label=f'd={d}')
    ax.set(xlabel='Steps',ylabel='Mean returns');ax.legend();fig.savefig(out/'recurrence.png');plt.close(fig)
    lengths=np.array([16,32,64,128,256]);y=[saw_samples(n,rng).mean() for n in lengths]
    fig,ax=plt.subplots();ax.loglog(lengths,y,'o-',label='Pivot samples');ax.loglog(lengths,y[0]*(lengths/lengths[0])**1.5,'--',label='n^1.5 reference');ax.legend();ax.set(xlabel='Steps',ylabel='Mean squared displacement');fig.savefig(out/'saw.png');plt.close(fig)
    print('SAW descriptive exponent',np.polyfit(np.log(lengths),np.log(y),1)[0])
    if args.csv:
        df=load_prices(args.csv);lags=np.unique(np.geomspace(1,min(500,len(df)-1),30).astype(int)); a=lag_msd(df,lags);np.savetxt(out/'financial_msd.csv',a,delimiter=',',header='lag_minutes,pairs,msd',comments='');fig,ax=plt.subplots();ax.loglog(a[:,0],a[:,2],'o-');ax.set(xlabel='Lag (minutes)',ylabel='Mean squared log-price increment');fig.savefig(out/'financial_msd.png');plt.close(fig)
if __name__=='__main__':main()
