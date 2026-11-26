import numpy as np
from walks import *
from financial import lag_msd
import pandas as pd

def test_walk():
    p=walk(100,4,np.random.default_rng(2));assert p.shape==(101,4);assert np.all(np.abs(np.diff(p,axis=0)).sum(1)==1)
    assert returns(np.array([[0],[1],[0],[-1]]))==1
    assert squared_displacement(np.array([[10,10],[13,14]]))==25

def test_pivot():
    p=np.column_stack((np.arange(30),np.zeros(30,dtype=int)));rng=np.random.default_rng(1)
    for _ in range(100):
        p=pivot(p,rng);assert len(set(map(tuple,p)))==len(p);assert np.all(np.abs(np.diff(p,axis=0)).sum(1)==1)

def test_gaps():
    df=pd.DataFrame({'Close':np.exp([0.,1.,8.,10.]),'timestamp':pd.to_datetime(['2020-01-01 09:00','2020-01-01 09:01','2020-01-02 09:00','2020-01-02 09:01'])});a=lag_msd(df,[1]);assert a[0,1]==2;assert np.isclose(a[0,2],2.5)
