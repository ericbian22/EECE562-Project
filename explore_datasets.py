"""Compare candidate datasets for the regime-detection project.

For each ticker: coverage, basic return statistics, and a two-state Gaussian
HMM fitted on data before 2016, scored by held-out log-likelihood per day
against a single Gaussian fitted on the same training data.
Run:  python explore_datasets.py
"""

import numpy as np

import data
import hmm

CANDIDATES = {
    "SPY": "1993-01-29",     # S&P 500 ETF, dividends included, tradable
    "^GSPC": "1950-01-03",   # S&P 500 index, price only, long history
    "QQQ": "1999-03-10",     # Nasdaq-100 ETF
    "IWM": "2000-05-26",     # Russell 2000 ETF
    "TLT": "2002-07-30",     # long Treasury ETF
}
rng = np.random.default_rng(562)
np.set_printoptions(precision=4, suppress=True)

for ticker, start in CANDIDATES.items():
    prices = data.load_prices(ticker, start=start)
    r = data.log_returns(prices)
    gaps = np.diff(r.index.values).astype("timedelta64[D]").astype(int)
    y = r.values
    kurt = ((y - y.mean())**4).mean() / y.var()**2
    y2 = y**2 - (y**2).mean()
    acf_sq = (y2[1:] * y2[:-1]).mean() / (y2**2).mean()
    print(f"\n=== {ticker}: {r.index[0].date()} to {r.index[-1].date()}, N = {len(y)}, "
          f"NaN = {int(np.isnan(y).sum())}, zero-return days = {int((y == 0).sum())}, "
          f"longest gap = {gaps.max()} days")
    print(f"    ann. mean = {252 * y.mean():.3f}, ann. vol = {np.sqrt(252) * y.std():.3f}, "
          f"kurtosis = {kurt:.1f}, lag-1 autocorr of y^2 = {acf_sq:.2f}")

    train, test = data.train_test_split(r)
    ytr, yte = train.values, test.values
    est, hist, finals = hmm.baum_welch(ytr, X=2, n_init=8, rng=rng)
    pinf = hmm.stationary_distribution(est.P)
    _, _, ll_te = hmm.hmm_filter(yte, hmm.HMMParams(est.P, est.q, est.sigma2, pinf))
    m, v = ytr.mean(), ytr.var()
    ll_gauss = (-0.5 * (np.log(2 * np.pi * v) + (yte - m)**2 / v)).sum()
    print(f"    train N = {len(ytr)}, test N = {len(yte)}, EM iters = {len(hist)}, "
          f"starts reaching best log-lik = {int((finals > finals.max() - 1e-2).sum())}/8")
    print(f"    P_ii = {np.diag(est.P)}, expected duration (days) = {1 / (1 - np.diag(est.P))}")
    print(f"    ann. mean by state = {252 * est.q}, ann. vol by state = {np.sqrt(252 * est.sigma2)}")
    print(f"    stationary = {pinf}")
    print(f"    held-out log-lik/day: HMM = {ll_te / len(yte):.4f}, single Gaussian = {ll_gauss / len(yte):.4f}")
