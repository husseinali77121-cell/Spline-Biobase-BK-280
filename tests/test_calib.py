"""اختبارات إن البرنامج المدموج بيدّي نفس نتايج البرامج التلاتة القديمة."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import calib  # noqa: E402

CONC = [0.0, 5.0, 18.1, 41.4, 97.3]
ABS = [0.0000, 0.0104, 0.0400, 0.0798, 0.1565]


# ── BK-280 القديم: حل دقيق 4×4 بعد استبعاد (0,0) ──
def _old_bk280(abs_, conc):
    abs_, conc = np.array(abs_), np.array(conc)
    m = (abs_ == 0) & (conc == 0)
    x, y = abs_[~m], conc[~m]
    A = np.vstack([x ** 3, x ** 2, x, np.ones_like(x)]).T
    return np.linalg.solve(A, y)


def test_cubic_matches_old_bk280_exactly():
    x, y, zero = calib.clean_points(ABS, CONC)
    assert zero and len(x) == 4
    np.testing.assert_allclose(calib.fit_cubic(x, y), _old_bk280(ABS, CONC), rtol=1e-9, atol=1e-9)


def test_cubic_matches_old_my_spline():
    # My-spline كان بيشيل الصفوف اللي الاتنين فيها صفر وبعدين polyfit درجة 3
    x = np.array(ABS[1:]); y = np.array(CONC[1:])
    x2, y2, _ = calib.clean_points(ABS + [0, 0], CONC + [0, 0])   # صفوف فاضية زيادة
    np.testing.assert_allclose(calib.fit_cubic(x2, y2), np.polyfit(x, y, 3))


def test_five_points_without_zero_no_longer_crashes():
    # البرنامج القديم كان بيقع هنا (np.linalg.solve على مصفوفة 5×4)
    x, y, _ = calib.clean_points([0.01, 0.04, 0.08, 0.15, 0.2], [5, 18, 41, 97, 130])
    assert len(calib.fit_cubic(x, y)) == 4


# ── Vit-D القديم: natural spline بيعدّي على (0,0) ──
def _old_vitd(abs_input):
    x = np.array(ABS); y = np.array(CONC)
    a, b, c, d, k = calib.natural_spline(x, y)  # نفس الكود حرفياً منقول
    idx = np.searchsorted(k, abs_input) - 1
    idx = max(0, min(idx, len(k) - 2))
    dx = abs_input - k[idx]
    return a[idx] + b[idx] * dx + c[idx] * dx ** 2 + d[idx] * dx ** 3


@pytest.mark.parametrize("v", [0.0, 0.005, 0.0104, 0.03, 0.06, 0.1, 0.1565])
def test_spline_matches_vitd_and_passes_through_points(v):
    x, y, _ = calib.clean_points(ABS, CONC, keep_zero=True)
    assert len(x) == 5   # (0,0) فضلت
    got, _ = calib.predict_spline(calib.natural_spline(x, y), v)
    assert got == pytest.approx(_old_vitd(v))


def test_spline_interpolates_every_standard():
    x, y, _ = calib.clean_points(ABS, CONC, keep_zero=True)
    sp = calib.natural_spline(x, y)
    for xi, yi in zip(x, y):
        assert calib.predict_spline(sp, xi)[0] == pytest.approx(yi, abs=1e-9)


def test_spline_against_scipy_natural():
    scipy = pytest.importorskip("scipy.interpolate")
    x, y, _ = calib.clean_points(ABS, CONC, keep_zero=True)
    cs = scipy.CubicSpline(x, y, bc_type="natural")
    sp = calib.natural_spline(x, y)
    for v in np.linspace(0, 0.1565, 25):
        assert calib.predict_spline(sp, v)[0] == pytest.approx(float(cs(v)), rel=1e-7, abs=1e-7)


# ── أدوات My-spline ──
def test_validation_score_thresholds_unchanged():
    assert calib.validation_score(0.99999, 0.5, 0.9995)[0] == "🟢 Excellent"
    assert calib.validation_score(0.9995, 2.5, 0.996)[0] == "🔵 Good"         # 2+2+1
    assert calib.validation_score(0.995, 2.5, 0.98)[0] == "🟡 Acceptable"     # 1+2+0
    assert calib.validation_score(0.9, 10, 0.9)[0] == "🔴 Failed"


def test_max_residual_ignores_blank_instead_of_returning_zero():
    y = np.array([0.0, 10, 20])
    pred = np.array([0.5, 11, 20])     # 10% انحراف في النقطة التانية
    assert calib.max_residual_pct(y, pred) == pytest.approx(10.0)


def test_outliers_skip_blank():
    x = np.array([0.001, 0.01, 0.04, 0.08, 0.15])
    y = np.array([0.0, 5, 18, 41, 97])
    co = calib.fit_cubic(x, y)
    assert all(i != 0 for i, _ in calib.detect_outliers(x, y, co, 0.0001))


def test_one_point_factor():
    x, y, f, k, cv = calib.one_point_factor([0.1, 0.2, 0.4], [10, 20, 40])
    assert k == pytest.approx(100) and cv == pytest.approx(0, abs=1e-9)


def test_duplicate_absorbance_rejected():
    assert calib.check_points(np.array([0.1, 0.1, 0.2, 0.3]), np.array([1, 2, 3, 4]))


def test_delta_and_range():
    assert calib.delta_pct(10, 12) == pytest.approx(20)
    assert calib.delta_pct(0, 5) == 0
    assert calib.in_range([0.01, 0.15], 0.1) and not calib.in_range([0.01, 0.15], 0.2)


# ── Monotonicity + PCHIP ──
BAD_ABS = [0.05, 0.2, 0.5, 0.9, 1.0]
BAD_CONC = [10, 40, 100, 300, 600]


def test_cubic_non_monotonic_detected():
    x, y, _ = calib.clean_points(BAD_ABS, BAD_CONC)
    co = calib.fit_cubic(x, y)
    chk = calib.monotonic_check(lambda v: np.polyval(co, v), x, y)
    assert not chk["ok"] and chk["direction"] == 1 and chk["bad_ranges"]
    lo, hi = chk["bad_ranges"][0]
    assert calib.in_bad_range(chk, (lo + hi) / 2)
    assert not calib.in_bad_range(chk, 1.0)


def test_natural_spline_non_monotonic_detected():
    x, y, _ = calib.clean_points([0] + BAD_ABS, [0] + BAD_CONC, keep_zero=True)
    sp = calib.natural_spline(x, y)
    chk = calib.monotonic_check(lambda v: calib.predict_spline(sp, v)[0], x, y)
    assert not chk["ok"]


def test_good_default_curve_is_monotonic():
    x, y, _ = calib.clean_points(ABS, CONC)
    co = calib.fit_cubic(x, y)
    assert calib.monotonic_check(lambda v: np.polyval(co, v), x, y)["ok"]


def test_decreasing_curve_direction():
    x = np.array([0.1, 0.3, 0.6, 1.0]); y = np.array([100, 60, 20, 5])
    pm = calib.pchip(x, y)
    chk = calib.monotonic_check(lambda v: calib.predict_pchip(pm, v), x, y)
    assert chk["ok"] and chk["direction"] == -1


def test_pchip_interpolates_and_stays_monotonic_on_bad_data():
    x, y, _ = calib.clean_points([0] + BAD_ABS, [0] + BAD_CONC, keep_zero=True)
    pm = calib.pchip(x, y)
    for xi, yi in zip(x, y):
        assert calib.predict_pchip(pm, xi) == pytest.approx(yi)
    chk = calib.monotonic_check(lambda v: calib.predict_pchip(pm, v), x, y)
    assert chk["ok"] and not chk["bad_ranges"]


def test_pchip_matches_scipy_if_available():
    interp = pytest.importorskip("scipy.interpolate")
    x, y, _ = calib.clean_points([0] + BAD_ABS, [0] + BAD_CONC, keep_zero=True)
    pm = calib.pchip(x, y)
    ref = interp.PchipInterpolator(x, y)
    xs = np.linspace(x.min(), x.max(), 101)
    np.testing.assert_allclose([calib.predict_pchip(pm, v) for v in xs], ref(xs), rtol=1e-10, atol=1e-10)


# ── Validation score with 0 degrees of freedom ──
def test_exact_fit_is_not_assessable():
    x, y, _ = calib.clean_points(ABS, CONC)
    assert calib.fit_dof(len(x)) == 0
    grade, _, _ = calib.validation_score(1.0, 0.0, 0.9999, calib.fit_dof(len(x)))
    assert grade == calib.NOT_ASSESSABLE


def test_grade_still_given_with_five_points():
    grade, _, _ = calib.validation_score(1.0, 0.0, 0.9999, calib.fit_dof(5))
    assert grade.endswith("Excellent")
    assert calib.validation_score(1.0, 0.0, 0.9999)[0].endswith("Excellent")   # بدون dof زي الأول


# ── مراجعة 24 ديسمبر 2026 ──
def test_drift_is_judged_on_concentration_not_on_coefficients():
    x, y, _ = calib.clean_points(ABS, CONC)
    old = calib.fit_cubic(x, y)
    new = calib.fit_cubic(x * np.array([1.01, 0.99, 1.01, 0.99]), y)
    assert max(abs(calib.delta_pct(o, n)) for o, n in zip(old, new)) > 15       # المعاملات اتحركت كتير
    assert max(abs(d[3]) for d in calib.delta_conc(old, new, x)) < 5            # والنتيجة لأ
    assert all(d[3] == pytest.approx(14) for d in calib.delta_conc(old, old * 1.14, x))


def test_a_bad_low_standard_fails_the_grade():
    x = np.array([.01, .05, .1, .2, .4, .8]); y = np.array([7, 25, 50, 100, 200, 400.])
    p = np.polyval(calib.fit_cubic(x, y), x)
    r2, worst = calib.compute_r2(y, p), calib.max_residual_pct(y, p)
    assert r2 > 0.9999 and worst > 5
    assert calib.validation_score(r2, worst, calib.linearity_r2(x, y), 2)[0] == "🔴 Failed"


def test_one_point_cv_uses_the_sample_sd():
    _, _, f, k, cv = calib.one_point_factor([1, 1, 1], [90, 100, 110])
    assert cv == pytest.approx(10)


def test_same_concentration_next_to_a_reversed_part_is_ambiguous_too():
    x, y, _ = calib.clean_points(BAD_ABS, BAD_CONC)
    co = calib.fit_cubic(x, y)
    chk = calib.monotonic_check(lambda v: np.polyval(co, v), x, y)
    lo, hi = chk["bad_ranges"][0]
    just_before = lo - (hi - lo) * 0.05
    assert calib.in_bad_range(chk, just_before, float(np.polyval(co, just_before)))
    assert not calib.in_bad_range(chk, 1.0, 600.0)


def test_low_end_of_the_cubic():
    x, y, _ = calib.clean_points(ABS, CONC)
    at_zero, ok = calib.low_end(calib.fit_cubic(x, y), x)
    assert ok and at_zero == pytest.approx(1.4417, abs=1e-3)
    assert not calib.low_end([0, 0, 100, -2], [0.05])[1]


def test_batch_lines():
    got = calib.parse_batch("0.045\n0,081\n٠٫١٢\nabc\nnan\n-1")
    assert [v for _, v in got] == [0.045, 0.081, 0.12, None, None, None]


@pytest.mark.parametrize("text, want", [
    ("0.1\n\n0.3", [0.1, None, 0.3]),                       # خانة فاضية في عمود Excel
    ("0.1\r\n\r\n \t\r\n0.4\r\n", [0.1, None, None, 0.4]),   # نسخ من ويندوز
    ("\n0.2", [None, 0.2]),                                  # أول عينة هي الناقصة
    ("0.1\n0.2\n\n\n  \n", [0.1, 0.2]),                     # الفاضي في الآخر مالوش عينات بعده
    ("", []), ("  \n\n", []), (None, []),
])
def test_a_blank_line_keeps_the_numbers_after_it(text, want):
    assert [v for _, v in calib.parse_batch(text)] == want


def test_negative_concentration_and_archive_entries():
    assert calib.check_points(np.array([.1, .2, .3, .4]), np.array([1, -2, 3, 4]))
    ok = dict(par_a=1, par_b="2", par_c=3, par_d=4, r2=1)
    assert calib.is_archive_entry(ok) and not calib.is_archive_entry({**ok, "par_a": "x"})
    assert not calib.is_archive_entry({"par_a": 1}) and not calib.is_archive_entry("x")
