import numpy as np
import pandas as pd
import pytest

from petrolml.evaluate import dev_holdout_split, walk_forward_splits
from petrolml.features import build_features, feature_columns, pretax_price, usd_per_gal_to_ppl
from petrolml.models import fit_model, make_model, recency_weights
from petrolml.sources.desnz import parse_csv
from petrolml.sources.eu_bulletin import parse_history
from petrolml.targets import build_targets

DESNZ_SAMPLE = (
    "Date,ULSP (Ultra low sulphur unleaded petrol) Pump price in pence/litre,"
    "ULSD (Ultra low sulphur diesel) Pump price in pence/litre,"
    "ULSP (Ultra low sulphur unleaded petrol) Duty rate in pence/litre,"
    "ULSD (Ultra low sulphur diesel) Duty rate in pence/litre,"
    "ULSP (Ultra low sulphur unleaded petrol) VAT percentage rate,"
    "ULSD (Ultra low sulphur diesel) VAT percentage rate\n"
    "09/06/2003,74.59,76.77,45.82,45.82,17.5,17.5\n"
    "14/12/2026,150.6,184.74,52.95,52.95,20,20\n"
)


def synthetic(n_weeks=120, seed=0):
    rng = np.random.default_rng(seed)
    mondays = pd.date_range("2020-01-06", periods=n_weeks, freq="W-MON")
    days = pd.bdate_range(mondays[0] - pd.Timedelta(days=30), mondays[-1] + pd.Timedelta(days=7))
    brent = 60 + np.cumsum(rng.normal(0, 1, len(days)))
    market = pd.DataFrame({
        "brent_usd_bbl": brent,
        "gasoline_nyh_usd_gal": brent / 42 + 0.4,
        "heatingoil_nyh_usd_gal": brent / 42 + 0.5,
        "gbpusd": 1.3,
        "brent_fut_usd_bbl": brent + 0.5,
        "rbob_fut_usd_gal": brent / 42 + 0.45,
    }, index=days)
    pump = pd.DataFrame({
        "date": mondays,
        "ulsp_ppl": 130 + np.cumsum(rng.normal(0, 0.5, n_weeks)),
        "ulsd_ppl": 140.0, "ulsp_duty": 52.95, "ulsd_duty": 52.95, "ulsp_vat": 20.0, "ulsd_vat": 20.0,
    })
    return pump, market


def test_parse_desnz_csv():
    df = parse_csv(DESNZ_SAMPLE)
    assert list(df.columns) == ["date", "ulsp_ppl", "ulsd_ppl", "ulsp_duty", "ulsd_duty", "ulsp_vat", "ulsd_vat"]
    assert df["date"].iloc[0] == pd.Timestamp("2003-06-09")
    assert df["ulsp_ppl"].iloc[1] == pytest.approx(150.6)


def test_unit_conversions():
    # $1/gal at $1.25/£ -> 100 / 3.785411784 / 1.25 p/l
    assert usd_per_gal_to_ppl(1.0, 1.25) == pytest.approx(21.1338, abs=1e-3)
    # 150p pump, 20% VAT, 52.95p duty -> 125 - 52.95
    assert pretax_price(150.0, 52.95, 20.0) == pytest.approx(72.05)


def test_features_do_not_use_same_day_or_future_market_data():
    pump, market = synthetic()
    f = build_features(pump, market)
    assert (f["market_date"] < f["date"]).all()
    # Perturbing market data on/after a Monday must not change that Monday's features.
    t = f["date"].iloc[60]
    market2 = market.copy()
    market2.loc[market2.index >= t] *= 3
    f2 = build_features(pump, market2)
    cols = feature_columns(f)
    pd.testing.assert_frame_equal(f.loc[f["date"] <= t, cols], f2.loc[f2["date"] <= t, cols])


def test_publication_lags_hide_recent_market_data():
    pump, market = synthetic()
    lag = 10
    lags = {c: lag for c in market.columns}
    f = build_features(pump, market, lags=lags)
    t = f["date"].iloc[60]
    market2 = market.copy()
    market2.loc[market2.index >= t - pd.Timedelta(days=lag)] *= 3  # not yet published at t
    f2 = build_features(pump, market2, lags=lags)
    cols = feature_columns(f)
    pd.testing.assert_frame_equal(f.loc[f["date"] <= t, cols], f2.loc[f2["date"] <= t, cols])
    # Without the lag the same perturbation would leak into week t.
    f3 = build_features(pump, market2)
    assert not f.loc[f["date"] == t, cols].equals(f3.loc[f3["date"] == t, cols])


def test_targets_on_hand_built_series():
    feats = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=6, freq="W-MON"),
                          "pretax_ppl": [70.0, 70.1, 71.0, 70.5, 70.5, 72.0],
                          "pump_ppl": 0.0, "vat_pct": 20.0})
    t = build_targets(feats, [1, 4], threshold=0.2)
    assert t["y_dir_1w"].tolist()[:5] == [0.0, 1.0, 0.0, 0.0, 1.0]
    assert np.isnan(t["y_dir_1w"].iloc[-1])
    assert t["y_rate_4w"].iloc[0] == pytest.approx(0.5 / 4)
    tern = build_targets(feats, [1], threshold=0.2, direction_mode="ternary")
    assert tern["y_dir_1w"].tolist()[:5] == [1.0, 2.0, 0.0, 1.0, 2.0]


def test_big_move_labels_use_pump_pence():
    feats = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=4, freq="W-MON"),
                          "pretax_ppl": [70.0, 71.0, 72.0, 70.0], "pump_ppl": 0.0, "vat_pct": 20.0})
    t = build_targets(feats, [1, 2], move_threshold_ppl=2.0)
    # +1p pre-tax = +1.2p at the pump: not big; +2p pre-tax = +2.4p: big
    assert t["y_pumpchg_1w"].iloc[0] == pytest.approx(1.2)
    assert t["y_rise_1w"].tolist()[:3] == [0.0, 0.0, 0.0]
    assert t["y_fall_1w"].tolist()[:3] == [0.0, 0.0, 1.0]   # -2p pre-tax = -2.4p
    assert t["y_rise_2w"].iloc[0] == 1.0
    assert np.isnan(t["y_rise_2w"].iloc[-1])


def test_calibration_makes_probabilities_honest():
    from petrolml.advice import alert_metrics, calibrate, fit_calibrator
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.3, 5000)
    y = (rng.uniform(size=5000) < true_p).astype(int)
    overconfident = np.clip(true_p * 3, 0, 1)  # a model that says 60% when it's 20%
    p = calibrate(fit_calibrator(overconfident, y), overconfident)
    assert p.mean() == pytest.approx(y.mean(), abs=0.01)
    hi = p > 0.2
    assert y[hi].mean() == pytest.approx(p[hi].mean(), abs=0.04)
    m = alert_metrics(y, p, 0.2)
    assert 0 < m["alert_precision"] <= 1 and m["alerts"] == hi.sum()
    assert fit_calibrator(overconfident, np.zeros(5000)) is None  # nothing to learn from


def test_price_range_covers_roughly_the_stated_share():
    from petrolml.advice import fit_range, predict_range, range_metrics
    rng = np.random.default_rng(1)
    n = 1200
    X = pd.DataFrame({"vol": rng.uniform(0.5, 3, n), "x": rng.normal(size=n)})
    y = pd.Series(X["x"] + rng.normal(size=n) * X["vol"])
    model = fit_range(X.iloc[:1000], y.iloc[:1000], 1, {"n_estimators": 100, "num_leaves": 7}, 0.8, 300)
    _, lo, hi = predict_range(model, X.iloc[1000:])
    m = range_metrics(y.iloc[1000:], lo, hi)
    assert 0.7 < m["coverage"] < 0.9
    # Wider ranges when volatility is high
    assert np.corrcoef(X["vol"].iloc[1000:], hi - lo)[0, 1] > 0.5


def test_rolling_calibration_follows_a_more_volatile_regime():
    from petrolml.advice import rolling_calibrate
    rng = np.random.default_rng(2)
    n_hist, n_new = 800, 150
    s_hist, s_new = rng.uniform(0, 0.2, n_hist), rng.uniform(0, 0.2, n_new)
    y_hist = (rng.uniform(size=n_hist) < s_hist * 0.3).astype(int)  # calm: events rarer than scores say
    y_new = (rng.uniform(size=n_new) < s_new * 3).astype(int)       # volatile: three times commoner
    pos_new = np.arange(n_hist, n_hist + n_new)
    static = rolling_calibrate(s_hist, y_hist, np.arange(n_hist), s_new, y_new, pos_new, 1, None)
    adaptive = rolling_calibrate(s_hist, y_hist, np.arange(n_hist), s_new, y_new, pos_new, 1, 26)
    late = slice(75, None)  # once some volatile weeks have been seen
    assert abs(adaptive[late].mean() - y_new[late].mean()) < abs(static[late].mean() - y_new[late].mean())
    # Week t never uses its own outcome: changing it leaves its probability unchanged.
    y_flip = y_new.copy(); y_flip[100] = 1 - y_flip[100]
    again = rolling_calibrate(s_hist, y_hist, np.arange(n_hist), s_new, y_flip, pos_new, 1, 26)
    assert again[100] == pytest.approx(adaptive[100])


def test_rolling_range_widens_after_volatility_rises():
    from petrolml.advice import fit_quantile_models, rolling_range
    rng = np.random.default_rng(3)
    n = 700
    X = pd.DataFrame({"x": rng.normal(size=n)})
    scale = np.where(np.arange(n) < 550, 1.0, 3.0)  # volatility triples, unseen by the features
    y = pd.Series(X["x"] + rng.normal(size=n) * scale)
    ests = fit_quantile_models(X.iloc[:450], y.iloc[:450], {"n_estimators": 50, "num_leaves": 4}, 0.8)
    lo, hi = rolling_range(ests, X, y, np.arange(500, n), 1, 26, 0.8)
    width = hi - lo
    assert width[-50:].mean() > 2 * width[:40].mean()


def test_verdict():
    from petrolml.advice import verdict
    cfg = {"move_threshold_ppl": 2.0, "alert_probability": 0.35, "decision_horizons": [1, 2]}

    def outlook(rise, fall):
        return pd.DataFrame({"horizon_w": [1, 2, 4], "p_big_rise": rise, "p_big_fall": fall})

    assert verdict(outlook([0.1, 0.4, 0.9], [0.0, 0.1, 0.0]), cfg)[0] == "Fill up now"
    assert verdict(outlook([0.1, 0.1, 0.9], [0.5, 0.2, 0.0]), cfg)[0] == "Wait if you can"
    # The 4-week horizon isn't a decision horizon
    assert verdict(outlook([0.1, 0.1, 0.9], [0.1, 0.1, 0.9]), cfg)[0] == "No real difference"


def test_single_class_training_window_falls_back_to_base_rate():
    from petrolml.evaluate import cross_validate
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=list("abc"))
    y = pd.Series(np.r_[np.zeros(300), (rng.uniform(size=100) < 0.2)].astype(int))
    folds = walk_forward_splits(400, 4, 1, 200)  # first folds see no events
    metrics, oof = cross_validate(make_model("classification", "lightgbm", {}, {}), "classification", X, y, folds)
    assert "p1" in oof and np.isfinite(metrics["average_precision"])


def test_parse_eu_bulletin_history():
    import io
    header = ["Consumer prices net of taxes", "CTR", "EUR_price_wo_tax_euro95", "NL_price_wo_tax_euro95"]
    rows = [[None, None, "Euro-super 95", "Euro-super 95"], ["Date", None, "1000 l", "1000 l"],
            [pd.Timestamp("2026-12-14"), "EUR_", 880.5, 918.9], [pd.Timestamp("2026-12-07"), "EUR_", 894.2, 925.0]]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=header).to_excel(buf, sheet_name="Prices wo taxes", index=False)
    out = parse_history(buf.getvalue(), {"EUR_price_wo_tax_euro95": "eu_petrol", "NL_price_wo_tax_euro95": "nl_petrol"})
    assert len(out) == 4
    eu = out[out["series_id"] == "eu_petrol"].set_index("date")["value"]
    assert eu[pd.Timestamp("2026-12-14")] == pytest.approx(880.5)


def test_new_features_present_and_turning_point_logic():
    pump, market = synthetic()
    market["eurusd"] = 1.1
    market["eu_pretax_petrol_eur_kl"] = 800.0
    f = build_features(pump, market)
    for col in ["margin_z_156w", "wsl_up_4w", "wsl_dn_4w", "unpassed_ppl", "weeks_since_turn",
                "other_pretax_chg_1w", "fuel_spread_ppl", "uk_vs_eu_ppl", "margin_fut_ppl"]:
        assert col in f.columns, col
    # A new regime starts at 0 weeks and moves since the turn start at zero.
    starts = f["weeks_since_turn"] == 0
    assert (f.loc[starts, "wsl_move_since_turn"].abs() < 1e-9).all()
    # Up and down sums are signed correctly.
    assert (f["wsl_up_4w"].dropna() >= 0).all() and (f["wsl_dn_4w"].dropna() <= 0).all()


def test_recency_weights_and_weighted_fit():
    dates = pd.Series(pd.date_range("2016-01-04", periods=520, freq="W-MON"))
    w = recency_weights(dates, 5)
    assert w.mean() == pytest.approx(1.0)
    assert w[-1] > w[0] and w[-1] / w[0] == pytest.approx(2 ** ((dates.iloc[-1] - dates.iloc[0]).days / 365.25 / 5))
    assert recency_weights(dates, None) is None
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(520, 3)), columns=list("abc"))
    y = (X["a"] > 0).astype(int)
    for name in ["logistic", "random_forest", "lightgbm"]:  # pipeline and plain estimators
        m = fit_model(make_model("classification", name, {}, {"recency_halflife_years": 5}), X, y, w)
        assert m.predict(X).shape == (520,)


@pytest.mark.parametrize("h", [1, 4])
def test_walk_forward_respects_gap(h):
    for tr, te in walk_forward_splits(600, 8, h, 156):
        assert te.min() - tr.max() > h  # labels of training rows end before test rows start
    split = dev_holdout_split(600, 104, h)
    assert split.dev_idx.max() + h < split.holdout_idx.min()
