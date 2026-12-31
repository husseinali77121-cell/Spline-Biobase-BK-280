"""calib.py — حسابات المعايرة (بدون Streamlit عشان تتختبر لوحدها).

مدموج من 3 برامج:
  • Spline-Biobase-BK-280  : معاملات Par A–D زي شاشة الجهاز (نقطة الصفر مستبعدة)
  • My-spline-new          : Validation score, outliers, one-point factor, delta check
  • Vit-D_concentraion     : Natural cubic spline (قطع بين كل نقطتين)

ملاحظة مهمة: مع 4 نقاط بعد استبعاد الصفر، polyfit (least squares) بيدّي
نفس الحل الدقيق اللي كان BK-280 بيحسبه بـ np.linalg.solve بالظبط.
مع أكتر من 4 نقاط، polyfit بيشتغل عادي بدل ما البرنامج القديم كان يقف بخطأ.
"""
from __future__ import annotations

import numpy as np

MISREAD_PCT = 10.0         # % — غلطة قراية في Standard لازم الحكم يقدر يشوفها قبل ما يقول «جاهزة»
GOOD_RESIDUAL = 3.0        # % — حد الانحراف في درجة Good
VISIBLE_SHIFT = 4.0        # % — غلطة بتحرّك الانحراف أقل من كده بتستخبى جوه حد Good + دقة القراءة (1%)
DRIFT_THRESHOLD = 10.0     # % فرق في التركيز — Delta check (بيتغيّر من الشاشة)
ONE_POINT_CV = 5.0         # % — One point end


# ───────────────────────── تجهيز النقاط ─────────────────────────
def clean_points(abs_vals, conc_vals, keep_zero=False):
    """يرجّع (x, y, zero_found) بعد شيل الصفوف الفاضية، مترتبة بالامتصاصية.

    keep_zero=False (Cubic Par A–D): نقطة (0,0) بتتشال من التركيب زي ما
    الجهاز بيعمل (BK-280 و My-spline الاتنين كانوا بيعملوا كده).
    keep_zero=True (Natural spline): (0,0) بتفضل نقطة في المنحنى زي Vit-D.
    أي Blank بامتصاصية ≠ 0 بيفضل في الحالتين.
    """
    x = np.asarray(abs_vals, dtype=float)
    y = np.asarray(conc_vals, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    zero = (x == 0) & (y == 0)
    if keep_zero and zero.sum() > 1:          # صفوف صفر زيادة (جدول فاضي)
        first = np.argmax(zero)
        drop = zero.copy()
        drop[first] = False
        x, y = x[~drop], y[~drop]
    elif not keep_zero:
        x, y = x[~zero], y[~zero]
    order = np.argsort(x, kind="stable")
    return x[order], y[order], bool(zero.any())


def half_rows(abs_vals, conc_vals):
    """أرقام الصفوف (من 1) اللي فيها خانة واحدة بس مكتوبة: كانت بتتشال من غير تنبيه."""
    x = np.asarray(abs_vals, dtype=float)
    y = np.asarray(conc_vals, dtype=float)
    return [int(i) + 1 for i in np.flatnonzero(np.isnan(x) != np.isnan(y))]


def check_points(x, y):
    """رسالة خطأ بالعربي أو None لو النقاط سليمة."""
    if len(x) < 4:
        return "الرجاء إدخال 4 نقاط على الأقل (بعد استبعاد نقطة الصفر)."
    if any(len(np.unique(np.asarray(y)[x == v])) > 1 for v in np.unique(x)):
        return "نفس الامتصاصية مكتوبة لتركيزين مختلفين — راجع الجدول."
    if len(np.unique(x)) < 4:
        return "الرجاء إدخال 4 امتصاصيات مختلفة على الأقل (تكرار نفس القراءة بيتحسب مرة واحدة)."
    return check_negative(x, y)


def check_negative(x, y):
    if np.any(np.asarray(y) < 0):
        return "فيه تركيز بالسالب — راجع الجدول."
    return None


# ───────────────────── Cubic polynomial (Par A–D) ─────────────────────
def fit_cubic(x, y):
    """Par A, B, C, D:  Conc = A·Abs³ + B·Abs² + C·Abs + D"""
    return np.polyfit(np.asarray(x, float), np.asarray(y, float), 3)


def predict_cubic(coeffs, abs_value):
    return np.polyval(coeffs, abs_value)


# ───────────────────── Natural cubic spline (Vit-D) ─────────────────────
def natural_spline(x, y):
    """نفس خوارزمية Vit-D_concentraion حرفياً. يرجّع (a, b, c, d, knots)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x) - 1
    h = np.diff(x)
    alpha = np.zeros(n)
    for i in range(1, n):
        alpha[i] = (3 / h[i]) * (y[i + 1] - y[i]) - (3 / h[i - 1]) * (y[i] - y[i - 1])
    l, mu, z = np.ones(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    for i in range(1, n):
        l[i] = 2 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
    a = y
    b, c, d = np.zeros(n), np.zeros(n + 1), np.zeros(n)
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2 * c[j]) / 3
        d[j] = (c[j + 1] - c[j]) / (3 * h[j])
    return a[:-1], b, c[:-1], d, x


def predict_spline(spline, abs_value):
    """يرجّع (التركيز, رقم القطعة) — نفس منطق Vit-D."""
    a, b, c, d, knots = spline
    idx = int(np.searchsorted(knots, abs_value) - 1)
    idx = max(0, min(idx, len(knots) - 2))
    dx = abs_value - knots[idx]
    return float(a[idx] + b[idx] * dx + c[idx] * dx ** 2 + d[idx] * dx ** 3), idx


# ───────────────────── Monotone PCHIP (Fritsch–Carlson) ─────────────────────
def pchip(x, y):
    """Monotone piecewise-cubic Hermite (نفس خوارزمية scipy.interpolate.PchipInterpolator).

    بيعدّي على كل نقطة، ولو النقاط نفسها طالعة (أو نازلة) على طول، المنحنى
    بينهم عمره ما يرجع لورا — يعني كل تركيز له امتصاصية واحدة بس.
    مكتوب بـ numpy عشان البرنامج مش معتمد على scipy. يرجّع (x, y, slopes).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    m = np.zeros(n)
    if n == 2:
        m[:] = delta[0]
        return x, y, m
    for k in range(1, n - 1):
        d0, d1 = delta[k - 1], delta[k]
        if d0 == 0 or d1 == 0 or np.sign(d0) != np.sign(d1):
            m[k] = 0.0
        else:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d0 + w2 / d1)

    def _edge(h0, h1, d0, d1):
        d = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(d) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(d) > abs(3 * d0):
            return 3 * d0
        return d
    m[0] = _edge(h[0], h[1], delta[0], delta[1])
    m[-1] = _edge(h[-1], h[-2], delta[-1], delta[-2])
    return x, y, m


def predict_pchip(model, abs_value):
    x, y, m = model
    v = float(abs_value)
    i = int(np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2))
    hh = x[i + 1] - x[i]
    t = (v - x[i]) / hh
    h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
    h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return float(h00 * y[i] + h10 * hh * m[i] + h01 * y[i + 1] + h11 * hh * m[i + 1])


# ───────────────────────── Monotonicity ─────────────────────────
def monotonic_check(predict, x, y, n_grid=2001):
    """يفحص إن المنحنى ماشي في اتجاه واحد جوه نطاق الـ Standards.

    predict: دالة Abs → Conc. بيقيّم المنحنى على n_grid نقطة بين أقل وأعلى Abs.
    الاتجاه المتوقع من أول وآخر Standard (عادة التركيز بيزيد مع الامتصاصية).
    يرجّع dict: ok, direction (+1/−1), bad_ranges [(abs_from, abs_to), ...] —
    المناطق اللي المنحنى فيها ماشي عكس الاتجاه، يعني نفس التركيز ليه أكتر من
    امتصاصية والنتيجة هناك مش موثوقة.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xs = np.linspace(float(np.min(x)), float(np.max(x)), n_grid)
    ys = np.array([float(predict(v)) for v in xs])
    direction = 1 if y[np.argmax(x)] >= y[np.argmin(x)] else -1
    span = float(np.max(ys) - np.min(ys)) or 1.0
    wrong = direction * np.diff(ys) < -1e-9 * span
    ranges = []
    i = 0
    while i < len(wrong):
        if wrong[i]:
            j = i
            while j + 1 < len(wrong) and wrong[j + 1]:
                j += 1
            ranges.append((float(xs[i]), float(xs[j + 1])))
            i = j + 1
        else:
            i += 1
    # أقل وأعلى تركيز في كل منطقة راجعة: أي قراءة بتركيز جواهم ليها امتصاصية تانية
    concs = []
    for lo, hi in ranges:
        part = ys[(xs >= lo) & (xs <= hi)]
        concs.append((float(np.min(part)), float(np.max(part))))
    return {"ok": not ranges, "direction": direction, "bad_ranges": ranges, "bad_conc": concs}


def in_bad_range(check, abs_value, conc=None):
    """True لو النتيجة ملتبسة: الامتصاصية جوه المنطقة الراجعة، أو التركيز نفسه بيطلع كمان
    من امتصاصية جوه المنطقة دي (القراءات اللي قبلها وبعدها على طول)."""
    check = check or {}
    if any(lo <= abs_value <= hi for lo, hi in check.get("bad_ranges", [])):
        return True
    return conc is not None and any(lo < conc < hi for lo, hi in check.get("bad_conc", []))


# ───────────────────────── جودة المعايرة ─────────────────────────
def compute_r2(y_actual, y_predicted):
    y_actual = np.asarray(y_actual, float)
    ss_res = np.sum((y_actual - y_predicted) ** 2)
    ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0


def residual_pct(y, y_pred):
    """نسبة الانحراف لكل نقطة؛ NaN للنقاط اللي تركيزها صفر (Blank)."""
    y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    nz = y != 0
    out[nz] = (y[nz] - np.asarray(y_pred)[nz]) / y[nz] * 100
    return out


def max_residual_pct(y, y_pred):
    """أقصى انحراف % على النقاط غير الصفرية.

    FIX: البرنامج القديم كان يرجّع 0 لو فيه أي نقطة تركيزها صفر،
    فالمعايرة كانت تطلع "Excellent" غلط.
    """
    r = residual_pct(y, y_pred)
    r = r[~np.isnan(r)]
    return float(np.max(np.abs(r))) if r.size else 0.0


def low_end(coeffs, x):
    """الـ Cubic بين الصفر وأول Standard (الجهاز بيحسب فيها برضه).

    يرجّع (التركيز عند Abs=0, ok). ok=False لو المنحنى بينزل تحت الصفر أو بيرجع لورا هناك.
    """
    xs = np.linspace(0.0, float(np.min(x)), 200)
    ys = np.polyval(coeffs, xs)
    tol = 1e-9 * (float(np.max(np.abs(ys))) or 1.0)
    return float(ys[0]), bool(np.all(ys >= -tol) and np.all(np.diff(ys) >= -tol))


def high_end(coeffs, x, limit=3.0):
    """أول Abs فوق أعلى Standard المنحنى بيبطل يطلع عندها (لحد `limit`)، أو None.

    الجهاز بيطبّق Par A–D على أي امتصاصية: بعد النقطة دي عينة أعلى بتطلع بتركيز أقل، وممكن سالب.
    """
    top = float(np.max(x))
    direction = np.sign(np.polyval(coeffs, top) - np.polyval(coeffs, float(np.min(x)))) or 1.0
    xs = np.linspace(top, max(limit, top), 3001)
    back = np.flatnonzero(direction * np.diff(np.polyval(coeffs, xs)) < 0)
    return float(xs[back[0]]) if back.size else None


def linearity_r2(x, y):
    lin = np.polyfit(x, y, 1)
    return compute_r2(y, np.polyval(lin, x))


NOT_ASSESSABLE = "⚪ Not assessable (exact fit)"


def fit_dof(n_points, n_params=4):
    """درجات الحرية للـ Cubic fit (4 معاملات)."""
    return int(n_points) - int(n_params)


def validation_score(r2, max_res_pct, r2_lin, dof=None):
    """(grade, color, description) — نفس معايير My-spline-new.

    dof = عدد النقاط − 4. لو 0 (4 نقاط بالظبط) المنحنى بيعدّي على كل النقاط،
    فـ R² = 1 والانحراف = 0 غصب عنه — مفيش أي معلومة عن الجودة، فبدل ما
    يطلع "Excellent" دايماً بيرجّع "Not assessable".
    """
    if dof is not None and dof <= 0:
        return (NOT_ASSESSABLE, "#6c757d",
                "4 نقاط بالظبط = المنحنى بيعدّي عليهم كلهم (exact fit)، فـ R² والانحراف "
                "مش بيقيسوا جودة المعايرة — اعتمد على الـ Linearity والـ Delta check والـ Controls، "
                "أو زوّد Standard خامس")
    if r2 < 0.99 or max_res_pct > 5:
        # نفس صف "Failed" في جدول المعايير: الـ R² بيتحكم فيه أعلى Standard، فمعايرة أقل
        # Standard فيها بعيد 8% كانت بتطلع "Good"
        return "🔴 Failed", "#dc3545", "معايرة فاشلة — أعد المعايرة"
    score = 0
    if r2 >= 0.9999:
        score += 3
    elif r2 >= 0.999:
        score += 2
    elif r2 >= 0.99:
        score += 1
    if max_res_pct <= 1:
        score += 3
    elif max_res_pct <= GOOD_RESIDUAL:
        score += 2
    elif max_res_pct <= 5:
        score += 1
    if r2_lin >= 0.999:
        score += 2
    elif r2_lin >= 0.995:
        score += 1
    if score >= 7:
        return "🟢 Excellent", "#28a745", "المنحنى قريب جدًا من كل النقاط"
    if score >= 5:
        return "🔵 Good", "#007bff", "المنحنى قريب من النقاط"
    if score >= 3:
        return "🟡 Acceptable", "#ffc107", "المنحنى مقبول — يُنصح بإعادة التحقق"
    return "🔴 Failed", "#dc3545", "معايرة فاشلة — أعد المعايرة"


def grade_points(x, y):
    """درجة الـ Cubic على النقاط دي (نفس اللي بيظهر في الشاشة)."""
    coeffs = fit_cubic(x, y)
    y_pred = np.polyval(coeffs, x)
    return validation_score(compute_r2(y, y_pred), max_residual_pct(y, y_pred), linearity_r2(x, y),
                            fit_dof(len(x)))


# ───────────────────────── هل المعايرة جاهزة؟ ─────────────────────────
def check_controls(coeffs, controls):
    """controls = [(الاسم، Abs، أقل مقبول، أعلى مقبول)] ← نفسهم ومعاهم التركيز المحسوب وهل جوه الحدود."""
    out = []
    for name, a, lo, hi in controls:
        conc = float(np.polyval(coeffs, a))
        out.append(dict(name=name, abs=float(a), low=float(lo), high=float(hi), conc=conc,
                        ok=bool(lo <= conc <= hi)))
    return out


def unseen_standards(x, y, controls=(), pct=MISREAD_PCT, visible=VISIBLE_SHIFT):
    """أرقام الـ Standards (من 0) اللي لو قراءتها غلط بـ pct% مفيش حاجة هتبيّن ده.

    الـ Cubic ليه 4 معاملات، فمع 5 نقاط بيلف نفسه على آخر Standard ويعدّي عليه حتى لو غلط:
    الانحراف بيطلع قريب من صفر والعينات هي اللي بتغلط. بنجرّبها على الأرقام نفسها: نزوّد وننقص
    قراءة كل Standard، ولو مفيش نقطة انحرافها اتحرك أكتر من `visible`% ولا كنترول خرج من حدوده،
    يبقى الغلطة مستخبية. تكرار قراءة الـ Standard (سطرين لنفس التركيز) بيخلي غلطته تبان.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    base = np.nan_to_num(residual_pct(y, np.polyval(fit_cubic(x, y), x)))
    out = []
    for i in range(len(x)):
        if y[i] == 0 or x[i] == 0:                  # Blank: مفيش نسبة تتحسب عليه
            continue
        for k in (1 + pct / 100, 1 - pct / 100):
            z = x.copy()
            z[i] *= k
            coeffs = fit_cubic(z, y)
            moved = np.nan_to_num(residual_pct(y, np.polyval(coeffs, z))) - base
            if np.max(np.abs(moved)) <= visible and all(c["ok"] for c in check_controls(coeffs, controls)):
                out.append(i)
                break
    return out


READY, NOT_CONFIRMED, NOT_READY = "✅ جاهزة", "🟡 لسه ما اتأكدتش", "⛔ ما تتستخدمش"


def readiness(grade, mono_ok, unseen, controls):
    """(الحكم، اللون، [الأسباب]) — الدرجة بتوصف قرب المنحنى من النقاط، وده لوحده مش «جاهزة».

    unseen = من unseen_standards، controls = من check_controls.
    """
    failed = [c["name"] for c in controls if not c["ok"]]
    why = []
    if grade.endswith("Failed"):
        why.append("المنحنى بعيد عن النقاط (Failed).")
    if not mono_ok:
        why.append("المنحنى بيرجع لورا جوه نطاق المعايرة.")
    if failed:
        why.append("كنترول بره حدوده: " + "، ".join(failed) + ".")
    if why:
        return NOT_READY, "#dc3545", why
    if not controls:
        why.append("لسه مفيش كنترول متسجل. اكتب قراءته تحت قبل أول عينة.")
    else:
        why.append("الكنترول جوه حدوده.")
    if unseen:
        names = "، ".join(f"Std {i + 1}" for i in unseen)
        why.append(f"لو قراءة {names} فيها غلطة {MISREAD_PCT:.0f}% مش هتبان لا في الدرجة ولا في الكنترول، والعينات "
                   "اللي جنبها هي اللي هتغلط. كرر قراءتها واكتبها في سطر جديد بنفس التركيز.")
    if grade.endswith("Acceptable") and len(controls) < 2:
        why.append(f"فيه نقطة بعيدة عن المنحنى أكتر من {GOOD_RESIDUAL:.0f}%، فلازم كنترولين واطي وعالي جوه حدودهم.")
    if controls and len(why) == 1:
        return READY, "#28a745", ["الكنترول جوه حدوده، وغلطة قراية في أي Standard كانت هتبان."]
    return NOT_CONFIRMED, "#b8860b", why


def detect_outliers(x, y, coeffs, threshold_pct=15):
    """[(index, deviation%)] — نقاط الـ Blank (تركيز صفر) مستبعدة."""
    y_pred = np.polyval(coeffs, x)
    out = []
    for i in range(len(y)):
        if y[i] == 0 or y_pred[i] == 0:
            continue
        pct = abs((y[i] - y_pred[i]) / y_pred[i]) * 100
        if pct > threshold_pct:
            out.append((i, float(pct)))
    return out


def one_point_factor(x, y):
    """(factors, mean_K, cv%) على النقاط الموجبة فقط، أو None."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = (x > 0) & (y > 0)
    if m.sum() < 2:
        return None
    f = y[m] / x[m]
    mean = float(np.mean(f))
    cv = float(np.std(f, ddof=1) / mean * 100) if mean else float("nan")
    return x[m], y[m], f, mean, cv


def delta_pct(old, new):
    return 0.0 if old == 0 else float((new - old) / abs(old) * 100)


def delta_conc(old_coeffs, new_coeffs, x):
    """فرق التركيز % بين معايرتين عند امتصاصية كل Standard: [(abs, old, new, %)].

    المعاملات نفسها ما ينفعش تتقارن: تغيّر 1% في الامتصاصية بيغيّر Par A–D عشرات في المية
    والتركيز ما بيتحركش غير 1–2%، وزيادة 14% في الأربعة مع بعض = 14% في نتيجة كل عينة.
    """
    out = []
    for v in np.asarray(x, float):
        old, new = float(np.polyval(old_coeffs, v)), float(np.polyval(new_coeffs, v))
        pct = 0.0 if old == new else float("inf") if old == 0 else (new - old) / abs(old) * 100
        out.append((float(v), old, new, pct))
    return out


def test_key(name):
    """«Ferritin »، «ferritin» و «FERRITIN» تحليل واحد."""
    return "".join(ch for ch in str(name or "").casefold() if ch.isalnum())


def same_standards(a, b):
    """نص تركيزات الـ Standards على الأقل واحدة؟ (من غير الصفر، لأنه في كل التحاليل)"""
    a, b = [[float(v) for v in vals if v and np.isfinite(v)] for vals in (a, b)]
    if not a or not b:
        return False
    hits = sum(any(np.isclose(v, w, rtol=1e-6) for w in b) for v in a)
    return hits * 2 >= max(len(a), len(b))


def same_test(old, new):
    """المعايرتين لنفس التحليل؟ كل واحدة {"test": الاسم، "conc": تركيزات الـ Standards}.

    لو الاسمين مكتوبين فالحكم بالاسم. لو واحد فيهم فاضي فالحكم بتركيزات الـ Standards: معايرة Ferritin
    كانت بتتقارن بمعايرة CRP اللي بعدها وتقول Drift بـ 90%.
    """
    a, b = test_key(old.get("test")), test_key(new.get("test"))
    if a and b:
        return a == b
    return same_standards(old.get("conc") or [], new.get("conc") or [])


def entry_test(entry):
    """سطر أرشيف ← {"test", "conc"}. السطور القديمة مالهاش اسم تحليل، فتركيزاتها من خانة standards."""
    conc = []
    for part in str(entry.get("standards") or "").split("|"):
        try:
            conc.append(float(part.split("→")[1]))
        except (IndexError, ValueError):
            continue
    return {"test": str(entry.get("test") or ""), "conc": conc}


def parse_batch(text):
    """[(السطر, القيمة أو None)] — بيقبل الأرقام العربي والفاصلة، وسطر غلط ما بيوقفش الباقي.

    رقم العينة = رقم السطر. السطر الفاضي (خانة فاضية في عمود منسوخ من Excel) بيفضل محسوب:
    لو اتشال، كل عينة بعده كانت بتاخد رقم اللي قبلها ونتيجتها تروح لعينة تانية. الفاضي في الآخر بس بيتشال.
    """
    out = []
    for raw in (text or "").rstrip().splitlines():
        s = raw.strip()
        if not s:
            out.append(("", None))
            continue
        try:
            v = float(s.replace("٫", ".").replace("،", ".").replace(",", "."))
        except ValueError:
            v = None
        out.append((s, v if v is not None and np.isfinite(v) and v >= 0 else None))
    return out


def is_archive_entry(a):
    """سطر أرشيف سليم: المعاملات و R² أرقام (قيمة نص كانت بتوقف رسم الأرشيف كله)."""
    try:
        return all(np.isfinite(float(a[k])) for k in ("par_a", "par_b", "par_c", "par_d", "r2"))
    except (KeyError, TypeError, ValueError):
        return False


def is_same_press(old, new, seconds=60):
    """نفس المعايرة اتحفظت من لحظات: الضغط على «حفظ» مرتين كان بيحطها في الأرشيف مرتين
    (الوقت بس اللي بيختلف ثانية أو اتنين، وممكن الاسم لو هو الوقت نفسه)."""
    from datetime import datetime
    # ready/controls: حفظ تاني بعد إدخال الكنترول مش نفس الضغطة
    keys = ("par_a", "par_b", "par_c", "par_d", "r2", "standards", "ready", "controls")
    try:
        gap = (datetime.fromisoformat(new["timestamp"]) - datetime.fromisoformat(old["timestamp"])).total_seconds()
        return abs(gap) <= seconds and all(old.get(k) == new.get(k) for k in keys)
    except (KeyError, TypeError, ValueError):
        return False


def in_range(x, abs_value):
    return float(np.min(x)) <= abs_value <= float(np.max(x))
