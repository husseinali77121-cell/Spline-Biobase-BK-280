"""«جاهزة» ما تطلعش على معايرة فيها Standard مقروء غلط، آخر واحد بالذات.

المنحنيات الحقيقية هنا معادلات مكتوبة برّه البرنامج، فالإجابة الصح معروفة من غيره.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import calib  # noqa: E402

TRUE = {  # Abs ← التركيز الحقيقي
    "quadratic": lambda a: 500 * a + 300 * a ** 2,
    "linear": lambda a: 620 * a,
    "sigmoid": lambda a: 120 * (a / (1.6 - a)) ** (1 / 1.3),
    "saturating": lambda a: 90 * (np.exp(1.9 * a) - 1),
}
LEVELS = {
    5: [0.05, 0.1, 0.2, 0.4, 0.8],
    6: [0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
    7: [0.03, 0.06, 0.12, 0.25, 0.4, 0.6, 0.85],
}


def verdict(x, y, controls=()):
    o = np.argsort(x)
    x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]
    coeffs = calib.fit_cubic(x, y)
    mono = calib.monotonic_check(lambda v: np.polyval(coeffs, v), x, y)["ok"]
    checked = calib.check_controls(coeffs, controls)
    return calib.readiness(calib.grade_points(x, y)[0], mono, calib.unseen_standards(x, y, controls), checked)[0]


@pytest.mark.parametrize("curve", TRUE)
@pytest.mark.parametrize("n", LEVELS)
@pytest.mark.parametrize("wrong", [0.7, 0.8, 0.9, 1.1, 1.2, 1.3])
def test_a_misread_standard_is_never_ready(curve, n, wrong):
    x = np.array(LEVELS[n])
    y = TRUE[curve](x)
    for i in range(n):
        read = x.copy()
        read[i] *= wrong
        assert verdict(read, y) != calib.READY, (curve, n, i + 1, wrong)


def test_noisy_readings_still_never_ready_without_a_control():
    rng = np.random.default_rng(7)
    for t in range(200):
        f = TRUE[list(TRUE)[t % 4]]
        lv = np.array(LEVELS[5 + t % 3])
        x = lv * (1 + rng.normal(0, 0.01, len(lv)))
        assert verdict(x, f(lv)) != calib.READY


def test_the_reported_case_top_standard_30_percent_high():
    x = np.array(LEVELS[5])
    y = TRUE["quadratic"](x)
    x[-1] *= 1.3
    assert calib.grade_points(x, y)[0].endswith("Excellent")           # الدرجة لوحدها لسه مخدوعة
    c = calib.fit_cubic(x, y)
    assert np.polyval(c, 0.7) / TRUE["quadratic"](0.7) == pytest.approx(0.906, abs=0.005)   # عينة أقل 9%
    assert calib.unseen_standards(x, y)[-1] == 4                       # آخر Standard ما يتأكدش من النقاط
    assert verdict(x, y) == calib.NOT_CONFIRMED
    target = TRUE["quadratic"](0.7)
    assert verdict(x, y, [("عالي", 0.7, target * 0.93, target * 1.07)]) == calib.NOT_READY


DUP_LEVELS = np.array([0.05, 0.05, 0.1, 0.1, 0.2, 0.4, 0.4, 0.8, 0.8])
DUP_READ = np.array([0.05, 0.0502, 0.1, 0.0996, 0.2, 0.4, 0.401, 0.8, 0.803])


def controls(f, high=0.6, shift=1.0):
    return [("واطي", 0.07, f(0.07) * 0.9, f(0.07) * 1.1),
            ("عالي", high, f(high) * 0.9 * shift, f(high) * 1.1 * shift)]


@pytest.mark.parametrize("curve", ["quadratic", "linear"])
def test_good_controls_alone_do_not_vouch_for_the_end_standards(curve):
    """غلطة 10% في آخر Standard بتحرّك الكنترول 5-6% بس، فبيفضل جوه حدوده (±10%)."""
    f = TRUE[curve]
    x = np.array(LEVELS[5])
    assert verdict(x, f(x), controls(f)) == calib.NOT_CONFIRMED
    assert 4 in calib.unseen_standards(x, f(x), controls(f))
    assert verdict(x, f(x), controls(f, shift=1.25)) == calib.NOT_READY


@pytest.mark.parametrize("curve", ["quadratic", "linear"])
def test_repeated_readings_and_a_control_are_ready_and_a_misread_repeat_is_caught(curve):
    f = TRUE[curve]
    y = f(DUP_LEVELS)
    assert calib.unseen_standards(DUP_READ, y) == []
    assert verdict(DUP_READ, y) == calib.NOT_CONFIRMED                 # من غير ولا كنترول
    assert verdict(DUP_READ, y, controls(f)) == calib.READY
    for i in range(len(y)):
        for wrong in (0.7, 0.85, 1.15, 1.3):
            read = DUP_READ.copy()
            read[i] *= wrong
            assert verdict(read, y, controls(f)) != calib.READY, (i, wrong)


@pytest.mark.parametrize("n", [5, 6])
def test_misread_with_passing_controls_is_not_ready(n):
    rng = np.random.default_rng(11)
    lv = np.array(LEVELS[n])
    for t in range(150):
        f = TRUE[list(TRUE)[t % 4]]
        read = lv * (1 + rng.normal(0, 0.01, n))
        read[t % n] *= 1 + rng.choice([-1, 1]) * rng.uniform(0.1, 0.35)
        assert verdict(read, f(lv), controls(f, high=0.7)) != calib.READY


def test_same_absorbance_twice_is_a_replicate_not_an_error():
    x = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 0.8])
    assert calib.check_points(x, TRUE["linear"](x)) is None
    y = TRUE["linear"](x)
    y[-1] += 5
    assert "تركيزين" in calib.check_points(x, y)
    assert calib.check_points([0.1, 0.1, 0.2, 0.3], [1, 1, 2, 3]) is not None     # 3 مستويات بس


def test_four_points_need_controls_too():
    x = np.array([0.0104, 0.04, 0.0798, 0.1565])
    y = np.array([5.0, 18.1, 41.4, 97.3])
    assert calib.unseen_standards(x, y) == [0, 1, 2, 3]
    assert verdict(x, y) == calib.NOT_CONFIRMED


def test_turn_back_above_the_top_standard():
    c = calib.fit_cubic([0.0104, 0.04, 0.0798, 0.1565], [5.0, 18.1, 41.4, 97.3])
    t = calib.high_end(c, [0.0104, 0.1565])
    a, b, k, _ = c
    root = max(np.roots([3 * a, 2 * b, k]).real)                        # المشتقة = صفر
    assert t == pytest.approx(root, abs=0.002)
    assert calib.high_end([0, 0, 600, 0], [0.1, 0.8]) is None


# ───────────── الصفحة نفسها ─────────────
def page(x, y):
    if not hasattr(sys.modules.get("streamlit"), "__path__"):           # الوهمي بتاع test_app_smoke
        sys.modules.pop("streamlit", None)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=60)
    at.session_state["df"] = pd.DataFrame({"Absorbance": x, "Concentration": y})
    at.run()
    next(b for b in at.button if "احسب (Calculate)" in b.label).click()
    at.run()
    assert not at.exception
    return at


def shown(at):
    return next(s for s in (calib.READY, calib.NOT_CONFIRMED, calib.NOT_READY)
                if any(f"margin:0'>{s}<" in m.value for m in at.markdown))


def control(at, which, a, lo, hi):
    run = at.session_state["calc_no"]
    for k, v in (("abs", a), ("lo", lo), ("hi", hi)):
        at.number_input(key=f"ctl_{which}_{k}_{run}").set_value(v)
    return at.run()


def save(at):
    at.button(key="save_archive").click()
    at.run()
    assert not at.exception
    return at.session_state["archive"][-1]


def test_page_ready_only_after_repeats_and_control_and_archives_the_verdict():
    f = TRUE["quadratic"]
    at = page(DUP_READ, f(DUP_LEVELS))
    assert shown(at) == calib.NOT_CONFIRMED
    assert not any("جاهزة للاستخدام" in m.value for m in at.markdown)
    assert save(at)["ready"] == calib.NOT_CONFIRMED
    control(at, "high", 0.6, 370.0, 450.0)
    assert shown(at) == calib.READY
    entry = save(at)
    assert entry["ready"] == calib.READY and "كنترول عالي 40" in entry["controls"]
    assert len(at.session_state["archive"]) == 2


def test_page_names_the_standards_nobody_vouches_for():
    f = TRUE["quadratic"]
    x = np.array(LEVELS[5])
    at = page(x, f(x))
    control(at, "low", 0.07, 30.0, 45.0)
    control(at, "high", 0.6, 370.0, 450.0)
    assert shown(at) == calib.NOT_CONFIRMED
    assert any("Std 5" in m.value and "كرر" in m.value for m in at.markdown)
    assert any("Std 5" in i.value for i in at.info)                      # تبويب الـ Outliers


def test_page_misread_top_with_a_failing_control():
    f = TRUE["quadratic"]
    x = np.array(LEVELS[5])
    read = x.copy()
    read[-1] *= 1.3
    at = page(read, f(x))
    assert shown(at) == calib.NOT_CONFIRMED
    control(at, "high", 0.7, f(0.7) * 0.93, f(0.7) * 1.07)
    assert shown(at) == calib.NOT_READY


def test_page_half_filled_control_does_not_count():
    f = TRUE["quadratic"]
    x = np.array(LEVELS[5])
    at = page(x, f(x))
    run = at.session_state["calc_no"]
    at.number_input(key=f"ctl_high_abs_{run}").set_value(0.6)
    at.run()
    assert any("كمّل" in w.value for w in at.warning) and shown(at) == calib.NOT_CONFIRMED


def test_page_backwards_curve_is_failed_everywhere():
    at = page([0.0817, 0.8792, 0.9621, 0.9868, 1.0453], [18.07, 27.43, 28.02, 28.32, 29.54])
    assert shown(at) == calib.NOT_READY
    entry = save(at)
    assert entry["grade"] == "🔴 Failed" and entry["ready"] == calib.NOT_READY


def test_controls_of_one_calibration_do_not_move_to_the_next():
    at = page(DUP_READ, TRUE["quadratic"](DUP_LEVELS))
    control(at, "high", 0.6, 370.0, 450.0)
    assert shown(at) == calib.READY
    next(b for b in at.button if "احسب (Calculate)" in b.label).click()
    at.run()
    assert shown(at) == calib.NOT_CONFIRMED
