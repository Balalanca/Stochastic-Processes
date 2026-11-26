"""Run the complete random-walk investigations; financial input is optional."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from walks import (walk,recurrence_samples,recurrence_reference,initial_saw,
                   count_self_intersections,saw_samples,scaling_fit)
from financial import (load_prices,segment_ids,increments,distribution_summary,
                       msd_analysis,near_origin_visits)


def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/name,dpi=150,bbox_inches='tight')
    plt.close(fig)


def random_walk_experiments(out,rng,quick=False):
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    p = walk(1000,1,rng)
    axes[0].plot(p[:,0]); axes[0].set(xlabel='Step',ylabel='Position',title='1D trajectory')
    p = walk(1000,2,rng)
    axes[1].plot(*p.T); axes[1].set(xlabel='x',ylabel='y',title='2D trajectory',aspect='equal')
    save(fig,out,'trajectories.png')
    lengths = np.unique(np.geomspace(5,2000 if quick else 100000,8 if quick else 20).astype(int))
    trials = 30 if quick else 200
    fig,axes = plt.subplots(2,2,figsize=(10,7))
    rows = []
    for d,ax in zip(range(1,5),axes.flat):
        samples = recurrence_samples(lengths,d,trials,rng)
        mean = samples.mean(axis=0)
        se = samples.std(axis=0,ddof=1)/np.sqrt(trials)
        ax.errorbar(lengths,mean,yerr=1.96*se,fmt='o-',label='Monte Carlo (approx. 95% CI)')
        ax.plot(lengths,recurrence_reference(lengths,d),'--',label='Asymptotic reference')
        ax.set(xscale='log',xlabel='Steps',ylabel='Mean returns',title=f'd = {d}')
        if d==1: ax.set_yscale('log')
        ax.legend(fontsize=8)
        rows.extend(zip(np.full(len(lengths),d),lengths,mean,se,(samples>0).mean(axis=0)))
    save(fig,out,'recurrence.png')
    np.savetxt(out/'recurrence.csv',rows,delimiter=',',header='dimension,steps,mean_returns,standard_error,probability_return_by_n',comments='')


def saw_experiments(out,rng,quick=False):
    fig,axes = plt.subplots(1,3,figsize=(12,4))
    for n,ax in zip([20,50,100],axes):
        start=perf_counter(); path=initial_saw(n,rng)
        elapsed=perf_counter()-start
        assert count_self_intersections(path)==0
        ax.plot(*path.T,'o-',markersize=2);ax.set(aspect='equal',title=f'{n} steps',xlabel='x',ylabel='y')
        print(f'SAW initialization {n}: {elapsed:.3f} s')
    save(fig,out,'saw_trajectories.png')
    lengths=np.unique(np.geomspace(10,80 if quick else 500,5 if quick else 10).astype(int))
    # Independent chains provide uncertainty estimates without treating thinned samples as IID.
    chains=3 if quick else 5
    means=np.array([[saw_samples(n,rng,burn=200 if quick else 2000,thin=3 if quick else 10,samples=50 if quick else 500).mean() for _ in range(chains)] for n in lengths])
    msd=means.mean(axis=1); se=means.std(axis=1,ddof=1)/np.sqrt(chains)
    alpha,intercept=scaling_fit(lengths,msd)
    fig,ax=plt.subplots(figsize=(7,5))
    ax.errorbar(lengths,msd,yerr=se,fmt='o',label='Independent chain means ± SE')
    ax.plot(lengths,np.exp(intercept)*lengths**alpha,label=f'Fit: exponent {alpha:.3f}')
    ax.plot(lengths,msd[-1]*(lengths/lengths[-1])**1.5,'--',label='Expected exponent 1.5')
    ax.plot(lengths,lengths,':',label='Simple random walk')
    ax.set(xscale='log',yscale='log',xlabel='Steps',ylabel='Mean squared displacement');ax.legend()
    save(fig,out,'saw.png')
    np.savetxt(out/'saw.csv',np.column_stack((lengths,msd,se,means)),delimiter=',',header='steps,msd,se,'+','.join(f'chain_{i+1}' for i in range(chains)),comments='')
    print('SAW descriptive scaling exponent:',alpha)
    return alpha


def financial_experiments(path,out):
    df=load_prices(path); price=df.Close.to_numpy(); z=np.log(price)
    summary={'observations':len(df),'first_timestamp':str(df.timestamp.iloc[0]),'last_timestamp':str(df.timestamp.iloc[-1])}
    for mode in ('observations','minutes'):
        seg=None if mode=='observations' else segment_ids(df)
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for row,(signal,label) in enumerate([(price,'Price'),(z,'Log price')]):
            x=increments(signal,seg); stats=distribution_summary(x)
            summary[f'{mode}_{label}']=stats
            axes[row,0].plot(signal);axes[row,0].set(xlabel='Observation',ylabel=label)
            axes[row,1].hist(x,bins=80,density=True,alpha=.6,label='Empirical')
            if stats['std']>0:
                grid=np.linspace(stats['mean']-5*stats['std'],stats['mean']+5*stats['std'],500)
                axes[row,1].plot(grid,norm.pdf(grid,stats['mean'],stats['std']),label='Gaussian fit')
            axes[row,1].set(xlabel=f'{label} increment',ylabel='Density');axes[row,1].legend()
        save(fig,out,f'financial_distributions_{mode}.png')
        a=msd_analysis(df,mode=mode)
        raw,adj=a['raw'],a['adjusted']
        summary[mode]={'alpha':a['alpha'],'alpha_detrended':a['alpha_detrended'],'trend_slope':a['slope'],
                       'near_origin_visits':near_origin_visits(z),'detrended_near_origin_visits':near_origin_visits(a['residual'])}
        fig,axes=plt.subplots(2,1,figsize=(9,7))
        axes[0].plot(z,label='Log price');axes[0].plot(a['trend'],'--',label='Linear trend');axes[0].legend()
        axes[1].loglog(raw[:,0],raw[:,2],label=f"Original: {a['alpha']:.3f}")
        axes[1].loglog(adj[:,0],adj[:,2],'--',label=f"Detrended: {a['alpha_detrended']:.3f}")
        valid=np.flatnonzero(np.isfinite(raw[:,2])&(raw[:,2]>0));i=valid[0]
        axes[1].loglog(raw[:,0],raw[i,2]*raw[:,0]/raw[i,0],':',label='Diffusive reference')
        axes[1].set(xlabel=f'Lag ({mode})',ylabel='MSD');axes[1].legend()
        save(fig,out,f'financial_msd_{mode}.png')
        np.savetxt(out/f'financial_msd_{mode}.csv',np.column_stack((raw,adj[:,2])),delimiter=',',header='lag,pairs,msd,detrended_msd',comments='')
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,signal,title in zip(axes,[z,a['residual']],['Log price','Detrended log price']):
            ax.plot(signal);ax.axhspan(signal[0]-.01,signal[0]+.01,alpha=.2);ax.set(title=f'{title}: {near_origin_visits(signal)} visits',xlabel='Observation')
        save(fig,out,f'financial_recurrence_{mode}.png')
    (out/'financial_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--csv');parser.add_argument('--quick',action='store_true');parser.add_argument('--seed',type=int,default=42);parser.add_argument('--output',type=Path,default=Path('results'));args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    random_walk_experiments(args.output,rng,args.quick)
    alpha=saw_experiments(args.output,rng,args.quick)
    if args.csv: financial_experiments(args.csv,args.output)
    else: print('Financial experiments skipped: supply --csv with historical prices.')
    (args.output/'simulation_summary.json').write_text(json.dumps({'seed':args.seed,'quick':args.quick,'saw_exponent':alpha},indent=2))

if __name__=='__main__': main()
