import numpy as np
import pytest
from src.splits import windows, split_indices, SIZES, STRATEGIES
from src.metrics import metrics, bds_h1


@pytest.mark.parametrize('L', SIZES)
@pytest.mark.parametrize('H', SIZES)
def test_windows(L,H):
    x,y,o=windows(np.arange(250),L,H)
    assert x.shape==(250-L-H+1,L)
    assert y.shape==(len(x),H)
    assert np.all(x[:,-1]+1==y[:,0])
    assert np.all(y[:,0]==o)


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_purge_and_causality(strategy):
    for tr,va in split_indices(800,14,28,strategy,smoke=True):
        assert not set((tr[:,None]+np.arange(28)).ravel()) & set((va[:,None]+np.arange(28)).ravel())
        if strategy=='forwardChaining':
            assert tr.max()+27<va.min()


@pytest.mark.parametrize('strategy',STRATEGIES)
def test_native_split(strategy):
    pytest.importorskip('tsxv')
    for tr,va in split_indices(2500,14,28,strategy):
        assert not set((tr[:,None]+np.arange(28)).ravel()) & set((va[:,None]+np.arange(28)).ravel())
        if strategy=='forwardChaining': assert tr.max()+27<va.min()


@pytest.mark.parametrize('H', SIZES)
def test_model_shape(H):
    from src.model import build
    model=build(7,H,(32,),(False,))
    y=model.predict(np.ones((5,7)),verbose=0)
    assert y.shape==(5,H)
    assert np.isfinite(y).all()


def test_metrics():
    y=np.array([[1.,2.],[3.,4.]])
    m=metrics(y,y+1)
    assert np.allclose(m['MAE'],1) and np.allclose(m['RMSE'],1)
    p,n=bds_h1(np.arange(100),np.random.default_rng(42).normal(size=100))
    assert 0<=p<=1 and n==100
