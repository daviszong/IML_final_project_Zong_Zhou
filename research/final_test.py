"""Final test of two frozen models. The specification was fixed before any 2024-2026 file was opened for this purpose (see EXPERIMENT_LOG.md).

formula (primary): 7 x curve slope per day on bill-auction days for 1, 3 and 6 mo, zero elsewhere. Nothing is fitted.
full (secondary):  formula + ridge on what it leaves over, using 55 trailing changes, weekday and first-day-of-week dummies and 3 residual
                   features, inputs clipped at +-3 training std, penalty by GCV.
Protocol: same as cross-validation. Refit every 252 days on the previous 2,000 days, with one purged row.
"""
from lab import *
from models import registry

FROZEN = ['formula', 'full']


def load_with_test():
    """Development yields followed by the 2024-2026 files. Days missing any of the 11 maturities are dropped (rule fixed in advance)."""
    new = pd.concat([pd.read_csv(f) for f in sorted(DATA.parent.glob('*_daily-treasury-rates.csv'))], ignore_index=True)
    new.columns = new.columns.str.lower()
    new['date'] = pd.to_datetime(new['date'], format='%m/%d/%Y')
    new = new.set_index('date').sort_index()[MATS]
    r = pd.concat([load_rates(), new])
    assert r.index.is_unique and r.index.is_monotonic_increasing and new.index.min() >= pd.Timestamp('2024-01-01')
    print(f"test files: {len(new)} days, {new.index.min().date()} to {new.index.max().date()}, {int(new.isna().any(axis=1).sum())} dropped for missing values")
    return r.dropna()


def test_folds(d, first_target):
    a0, n = int(np.argmax(d['next'] >= pd.Timestamp(first_target))), len(d['Y'])
    return [(np.arange(a - 1 - TRAIN, a - 1), np.arange(a, min(a + VAL, n))) for a in range(a0, n, VAL)]


def score(d, first_target):
    """Forecasts of both frozen models (and zero) for every day whose target is on or after first_target."""
    folds, reg = test_folds(d, first_target), registry(d, calendar(d))
    for a, b in folds: assert d['next'][a[-1]] < d['next'][b[0]] and d['next'][a[-1]] <= d['dates'][b[0]]
    idx = np.concatenate([b for _, b in folds])
    P = {k: run_cv(reg[k][1], folds) for k in FROZEN}
    P['zero'] = np.zeros_like(P['full'])
    return idx, folds, P
