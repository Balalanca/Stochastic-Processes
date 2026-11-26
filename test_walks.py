import numpy as np
import pandas as pd
import pytest
from walks import *
from financial import *

@pytest.mark.parametrize('d',[1,2,3,4])
@pytest.mark.parametrize('n',[10,100,500])
def test_walk(n,d):
    path=walk(n,d,np.random.default_rng(42))
    assert path.shape==(n+1,d)
    assert np.all(path[0]==0)
    assert np.all(np.abs(np.diff(path,axis=0)).sum(1)==1)

def test_return_count():
    assert returns(np.array([[0],[1],[0],[-1],[0]]))==2

def test_recurrence_prefixes():
    a=recurrence_samples([1,2,10,50],2,20,np.random.default_rng(7))
    assert np.all(a[:,0]==0) and np.all(np.diff(a,axis=1)>=0)

@pytest.mark.parametrize('path,count',[([(0,0),(1,0),(2,0)],0), ([(0,0),(1,0),(1,1),(1,0)],1), ([(0,0),(1,0),(1,1),(1,0),(0,0)],2)])
def test_intersections(path,count):
    assert count_self_intersections(np.array(path))==count

def test_saw_initialization_and_pivot():
    rng=np.random.default_rng(42);path=initial_saw(30,rng)
    for _ in range(100):
        path=pivot(path,rng)
        assert count_self_intersections(path)==0
        assert np.all(np.abs(np.diff(path,axis=0)).sum(1)==1)
    assert np.all(path[0]==0)

def test_scaling():
    assert np.isclose(scaling_fit([1,2,4],[3,12,48])[0],2)

def test_gap_handling():
    df=pd.DataFrame({'Close':np.exp([0.,1.,8.,10.]),'timestamp':pd.to_datetime(['2020-01-01 09:00','2020-01-01 09:01','2020-01-02 09:00','2020-01-02 09:01'])})
    a=lag_msd(df,[1]);assert a[0,1]==2;assert np.isclose(a[0,2],2.5)
    assert signal_msd(np.log(df.Close),[1])[0,1]==3

def test_detrend():
    y=2*np.arange(20)+3;res,trend,a,b=detrend(y)
    assert np.allclose(res,0) and np.allclose(trend,y)
    assert np.isclose(a,2) and np.isclose(b,3)

def test_near_origin():
    assert near_origin_visits([0.,.001,.02,-.005])==3
    assert near_origin_visits([0.,.001,.02,-.005],include_initial=False)==2

def test_invalid_price(tmp_path):
    p=tmp_path/'prices.csv';p.write_text('Date,Time,Close\n01/01/2020,0930,100\n01/01/2020,0931,0\n01/01/2020,0932,102\n')
    with pytest.raises(ValueError):load_prices(p)
