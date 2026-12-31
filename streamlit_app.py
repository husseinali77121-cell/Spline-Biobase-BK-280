"""Orange Calibration Tool — BK-280 Spline (مدموج)

دمج 3 برامج في برنامج واحد:
  • Spline-Biobase-BK-280  → Par A–D زي شاشة الجهاز
  • My-spline-new          → Validation, Outliers, One-point, Delta check, Archive, Simulator
  • Vit-D_concentraion     → Natural cubic spline (اختياري)
الحسابات كلها في calib.py ومختبرة في tests/test_calib.py.
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import calib  # noqa: E402
from archive_store import Archive, ArchiveError  # noqa: E402

APP_TITLE = "🧪 Orange Calibration Tool — BK-280 Spline"
M_CUBIC = "Cubic — Par A·B·C·D (جهاز BK-280)"
M_SPLINE = "Natural spline — قطع بين النقاط (Vit-D)"
M_PCHIP = "Monotone — PCHIP (منحنى ما بيرجعش لورا)"

st.set_page_config(page_title="Orange Calibration Tool", page_icon="🧪", layout="wide")
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display: none;}
        [data-testid="manage-app-button"] {display: none !important;}
    </style>
""", unsafe_allow_html=True)


def now():
    """توقيت القاهرة (سيرفر Streamlit شغال بـ UTC)."""
    return datetime.now(ZoneInfo("Africa/Cairo"))


def _secret(section, key, default=None):
    try:
        return st.secrets[section][key]
    except Exception:
        return default


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ══════════════════════ الدخول (اختياري) ══════════════════════
# بيشتغل بس لو الـ Secrets فيها:
#   [allowed_emails]  emails = ["..."]
#   [app]             password = "..."
# من غيرهم البرنامج بيفتح على طول (زي BK-280 القديم).
ALLOWED = _secret("allowed_emails", "emails")
APP_PASS = _secret("app", "password")
# باسورد من غير إيميلات (أو العكس) كان بيسيب البرنامج مفتوح: أي واحدة منهم بتقفله
LOGIN_ON = bool(ALLOWED) or bool(APP_PASS)

if "authenticated" not in st.session_state:
    st.session_state.authenticated = not LOGIN_ON


def contact_block():
    name = _secret("contact", "name", "Dr / Hussein Ali")
    lines = [f"<p style='margin:4px 0; font-weight:bold;'>{name}</p>"]
    phone = _secret("contact", "phone")
    mail = _secret("contact", "email")
    if phone:
        lines.append(f"<p style='margin:4px 0;'>📱 T: {phone}</p>")
    if mail:
        lines.append(f"<p style='margin:4px 0;'>📧 Email: {mail}</p>")
    st.markdown("<div style='text-align:center; padding:10px 0 20px 0;'>"
                "<p style='color:#E07B00; font-weight:bold; font-size:16px;'>📞 للتواصل &nbsp; Contact</p>"
                + "".join(lines) + "</div>", unsafe_allow_html=True)


if not st.session_state.authenticated:
    st.markdown("<br>", unsafe_allow_html=True)
    col_center = st.columns([1, 1.2, 1])[1]
    with col_center:
        st.markdown(f"## {APP_TITLE}")
        st.markdown("#### 🔐 تسجيل الدخول")
        if not APP_PASS:
            st.error("🔒 الإيميلات متسجلة في الـ Secrets من غير باسورد — ضيف [app] password.")
            st.stop()
        login_email = (st.text_input("البريد الإلكتروني", placeholder="example@lab.com", key="login_email")
                       if ALLOWED else "")
        login_pass = st.text_input("كلمة المرور", type="password", key="login_pass")
        if st.button("دخول ▶", type="primary", width="stretch"):
            ok_mail = not ALLOWED or login_email.strip().lower() in [str(e).strip().lower() for e in ALLOWED]
            if ok_mail and login_pass == str(APP_PASS):
                st.session_state.authenticated = True
                st.session_state.logged_email = login_email.strip().lower()
                st.rerun()
            else:
                st.error("❌ بيانات الدخول غير صحيحة.")
        st.markdown("---")
        contact_block()
    st.stop()

# ══════════════════════ الهيدر ══════════════════════
col_title, col_user = st.columns([4, 1])
with col_title:
    st.title(APP_TITLE)
with col_user:
    if LOGIN_ON:
        st.markdown(f"<br><small>👤 {st.session_state.get('logged_email', '')}</small>",
                    unsafe_allow_html=True)
        if st.button("تسجيل خروج", key="logout"):
            st.session_state.authenticated = False
            st.rerun()

# ══════════════════════ الحالة ══════════════════════
DEFAULT_DF = pd.DataFrame({
    "Absorbance": [0.0000, 0.0104, 0.0400, 0.0798, 0.1565],
    "Concentration": [0.0, 5.0, 18.1, 41.4, 97.3],
})
for k, v in {"df": DEFAULT_DF, "result": None, "prev_coeffs": None, "prev_name": "", "prev_of": None,
             "skipped": None, "names": {}, "archive": []}.items():
    if k not in st.session_state:
        st.session_state[k] = v

_token, _repo = _secret("archive", "token"), _secret("archive", "repo")
STORE = (Archive(str(_token), str(_repo), str(_secret("archive", "branch", "main"))) if _token and _repo else None)
if STORE and "archive_loaded" not in st.session_state:
    try:
        st.session_state.archive = [a for a in STORE.load() if calib.is_archive_entry(a)]
        st.session_state.archive_loaded = True
    except ArchiveError as e:
        st.warning(f"⚠️ الأرشيف المحفوظ ماتفتحش: {e}")


def keep(entries):
    """يضيف للأرشيف المفتوح، وللأرشيف الدايم لو متفعّل. يرجّع True لو اتحفظ على GitHub."""
    if not (len(entries) == 1 and any(calib.is_same_press(a, entries[0]) for a in st.session_state.archive)):
        st.session_state.archive.extend(entries)
    if not (STORE and entries):
        return False
    try:
        st.session_state.archive = [a for a in STORE.add(entries) if calib.is_archive_entry(a)]
        return True
    except ArchiveError as e:
        st.error(f"⚠️ المعايرة في الصفحة دي بس وماتحفظتش على GitHub: {e}. نزّل ملف JSON من تبويب Archive.")
        return False


# ══════════════════════ الإدخال ══════════════════════
method = st.radio("طريقة الحساب", [M_CUBIC, M_SPLINE, M_PCHIP], horizontal=True, key="method",
                  help="Cubic: المعاملات اللي بتتكتب في الجهاز. Spline: منحنى بيعدّي على كل نقطة. "
                       "PCHIP: بيعدّي على كل نقطة ومضمون ما يرجعش لورا (monotone) بين الـ Standards.")

st.write("### 📋 جدول بيانات المعايرة")
col_table, col_hint = st.columns([3, 1])
with col_hint:
    if method == M_CUBIC:
        st.info("أدخل الـ Standards من أقل لأعلى تركيز.\n\nنقطة (0,0) بتتشال من التركيب زي ما الجهاز بيعمل.")
    else:
        st.info("أدخل الـ Standards.\n\nهنا نقطة (0,0) بتفضل جزء من المنحنى.")
with col_table:
    edited_df = st.data_editor(st.session_state.df, num_rows="dynamic", width="stretch", key="editor")

col_test, col_name = st.columns(2)
with col_test:
    test_name = st.text_input("اسم التحليل:", placeholder="مثال: Ferritin", key="test_name",
                              help="المعايرة بتتقارن بمعايرة نفس التحليل بس، وبتتحفظ في الأرشيف باسمه.").strip()
with col_name:
    cal_name = st.text_input("اسم هذه المعايرة (اختياري):", placeholder="مثال: Ferritin Run#1 — 2026-11-28",
                             key="cal_name").strip()



def name_clash(of):
    """اسم المعايرة ده اتكتب قبل كده لتحليل تاني؟ (الخانة بتفضل زي ما هي لما الجدول يتغيّر)"""
    if not cal_name:
        return False
    used = st.session_state.names.get(cal_name)
    others = [used] if used else []
    others += [calib.entry_test(a) for a in st.session_state.archive if str(a.get("name")) == cal_name]
    return any(not calib.same_test(o, of) for o in others)


df_in = edited_df.apply(pd.to_numeric, errors="coerce")
_table = df_in[["Absorbance", "Concentration"]].to_numpy(dtype=float)
if st.button("🔬 احسب (Calculate)", type="primary"):
    keep_zero = method in (M_SPLINE, M_PCHIP)
    x, y, zero = calib.clean_points(df_in["Absorbance"], df_in["Concentration"], keep_zero=keep_zero)
    if keep_zero:
        err = (None if len(x) >= 3 and len(np.unique(x)) == len(x)
               else "الطريقة دي محتاجة 3 نقاط على الأقل بامتصاصيات مختلفة.") or calib.check_negative(x, y)
    else:
        err = calib.check_points(x, y)
    half = calib.half_rows(df_in["Absorbance"], df_in["Concentration"])
    if half:
        err = f"الصف {'، '.join(map(str, half))} فيه خانة ناقصة — كمّله أو امسحه."
    if err:
        st.error(err)
    else:
        this = {"test": test_name, "conc": [float(v) for v in y]}
        ss = st.session_state
        ss.skipped = None
        # المعايرة القديمة لتحليل تاني؟ ما تتقارنش بيها، حتى لو هو اللي كان مختارها للتحليل اللي فات
        if ss.prev_of and not calib.same_test(ss.prev_of, this):
            ss.prev_coeffs, ss.prev_name, ss.prev_of = None, "", None
        if cal_name and not name_clash(this):
            ss.names[cal_name] = this
        # الجدول الأصلي ما بيتغيّرش: الـ data_editor فاكر التعديلات لوحده
        if method == M_CUBIC:
            coeffs = calib.fit_cubic(x, y)
            old = st.session_state.result
            # المقارنة بالحساب اللي فات بس لو الأرقام اتغيّرت (الضغط مرتين كان بيقول "مفيش
            # Drift" لأنه بيقارن المعايرة بنفسها)، ومن غير ما نمسح معايرة قديمة اختارها بنفسه
            if (old and old.get("method") == M_CUBIC and not st.session_state.prev_name
                    and not np.allclose(old["coeffs"], coeffs)):
                if calib.same_test(old["of"], this):
                    ss.prev_coeffs, ss.prev_of = old["coeffs"], old["of"]
                else:
                    ss.skipped = old
            st.session_state.result = dict(method=M_CUBIC, x=x, y=y, coeffs=coeffs, zero=zero,
                                           mono=calib.monotonic_check(lambda v: np.polyval(coeffs, v), x, y))
        elif method == M_SPLINE:
            sp = calib.natural_spline(x, y)
            st.session_state.result = dict(method=M_SPLINE, x=x, y=y, spline=sp, zero=zero,
                                           mono=calib.monotonic_check(
                                               lambda v: calib.predict_spline(sp, v)[0], x, y))
        else:
            pm = calib.pchip(x, y)
            st.session_state.result = dict(method=M_PCHIP, x=x, y=y, pchip=pm, zero=zero,
                                           mono=calib.monotonic_check(
                                               lambda v: calib.predict_pchip(pm, v), x, y))

        st.session_state.result["table"] = _table
        st.session_state.result["of"] = this
        st.session_state.calc_no = st.session_state.get("calc_no", 0) + 1   # كنترولات كل حساب لوحده

res = st.session_state.result
if res is not None and not np.array_equal(res["table"], _table, equal_nan=True):
    st.warning("✏️ الجدول اتغيّر بعد آخر حساب — اضغط «احسب» عشان النتيجة تطلع على الأرقام الجديدة.")
    res = None
if res is not None and res["method"] != method:
    st.info("غيّرت طريقة الحساب — اضغط «احسب» تاني.")
    res = None
if res is not None and res["of"]["test"] != test_name:
    if res["of"]["test"]:
        st.info("غيّرت اسم التحليل — اضغط «احسب» تاني.")
        res = None
    else:
        res["of"]["test"] = test_name           # الاسم اتكتب بعد الحساب


def curve_plot(x, y, xs, ys, title, extra=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xs, ys, color="blue", linewidth=2, label="Fit")
    ax.scatter(x, y, color="red", zorder=5, s=60, label="Calibrators")
    if extra:
        extra(ax)
    ax.set_xlabel("Absorbance")
    ax.set_ylabel("Concentration")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def mono_warning(mono):
    """تحذير واضح لو المنحنى مش ماشي في اتجاه واحد جوه نطاق الـ Standards."""
    if not mono or mono["ok"]:
        return
    rng = "، ".join(f"{lo:.4f} → {hi:.4f}" for lo, hi in mono["bad_ranges"])
    st.error("🚨 **المنحنى مش Monotonic جوه نطاق المعايرة** — بيرجع لورا بين Abs: "
             f"{rng}.\n\nفي المنطقة دي نفس التركيز ليه أكتر من امتصاصية، فنتيجة أي عينة هناك "
             "ملتبسة ومش موثوقة. راجع الـ Standards (نقطة غلط؟) أو استخدم طريقة "
             f"**{M_PCHIP}** اللي مضمون إنها ما ترجعش لورا.")


CONTROL_ROWS = (("كنترول واطي", "low"), ("كنترول عالي", "high"), ("كنترول تالت (اختياري)", "extra"))


def control_inputs(run):
    """خانات الكنترول ← ([(الاسم، Abs، من، إلى)]، [رسايل الناقص])."""
    rows, problems = [], []
    for label, key in CONTROL_ROWS:
        cols = st.columns([2, 1, 1, 1])
        cols[0].markdown(f"**{label}**")
        vals = [c.number_input(t, min_value=0.0, value=None, format=f, key=f"ctl_{key}_{k}_{run}")
                for c, t, f, k in zip(cols[1:], ("Abs المقروءة", "أقل مقبول", "أعلى مقبول"),
                                      ("%.4f", "%.3f", "%.3f"), ("abs", "lo", "hi"))]
        if all(v is None for v in vals):
            continue
        if any(v is None for v in vals):
            problems.append(f"{label}: كمّل القراءة والحدين.")
        elif vals[1] >= vals[2]:
            problems.append(f"{label}: أقل مقبول لازم يكون أصغر من أعلى مقبول.")
        else:
            rows.append((label.split(" (")[0], *vals))
    return rows, problems


def simulator(predict, x, mono=None):
    """محاكي عينة واحدة + Batch — مشترك بين الطرق."""
    st.write("### 🔍 Sample Simulator")
    test_abs = st.number_input("أدخل قيمة Absorbance:", min_value=0.0, format="%.4f",
                               step=0.0001, key="test_absorbance")
    if test_abs > 0:
        conc = predict(test_abs)
        st.metric("Concentration المحسوب", f"{conc:.3f}")
        if calib.in_bad_range(mono, test_abs, conc):
            st.error("🚨 القيمة دي في منطقة المنحنى فيها بيرجع لورا (Non-monotonic) — "
                     "التركيز ده ممكن يقابل أكتر من امتصاصية؛ النتيجة ملتبسة ومش موثوقة.")
        elif calib.in_range(x, test_abs):
            st.success(f"✅ القيمة ضمن نطاق المعايرة ({min(x):.4f} → {max(x):.4f})")
        elif test_abs < min(x):
            st.warning(f"⚠️ القيمة {test_abs:.4f} أقل من أول Standard ({min(x):.4f}) — الرقم تقريبي "
                       "(Extrapolation) والتخفيف مش هيفيد؛ النتيجة تحت مدى المعايرة.")
        else:
            st.warning(f"⚠️ القيمة {test_abs:.4f} خارج نطاق المعايرة ({min(x):.4f} → {max(x):.4f}) "
                       "— النتيجة تقريبية (Extrapolation)؛ يُنصح بالتخفيف وإعادة القياس.")
    st.write("---")
    st.write("#### 📋 Batch — عدة عينات مرة واحدة:")
    batch = st.text_area("قيم Absorbance (كل قيمة في سطر):", placeholder="0.045\n0.081\n0.120", height=140)
    if st.button("احسب Batch", key="batch_calc"):
        rows = calib.parse_batch(batch)
        vals = [v for _, v in rows if v is not None]
        bad = [f"S{i + 1}: {s}" for i, (s, v) in enumerate(rows) if v is None and s]
        blank = [f"S{i + 1}" for i, (s, v) in enumerate(rows) if not s]
        if bad:
            st.error("السطور دي مش أرقام صالحة، فعيناتها من غير نتيجة: " + " · ".join(bad[:10]))
        if blank and vals:
            st.warning("⚠️ فيه سطور فاضية وسط القراءات، ورقم العينة هو رقم السطر، فالعينات دي من غير نتيجة: "
                       + " · ".join(blank[:10]) + (" …" if len(blank) > 10 else "")
                       + ". لو مفيش عينات ناقصة، امسح السطور الفاضية واحسب تاني.")
        if vals:
            def status(s, a):
                if a is None:
                    return "⛔ Not a number" if s else "⛔ No reading (blank line)"
                return ("🚨 Non-monotonic (ambiguous)" if calib.in_bad_range(mono, a, predict(a))
                        else "✅ In Range" if calib.in_range(x, a)
                        else "⚠️ Below range" if a < min(x) else "⚠️ Above range (dilute)")
            # كل سطر ليه صف، حتى اللي من غير نتيجة: ترقيم الجدول والـ CSV هو ترقيم القايمة اللي اتلصقت
            bdf = pd.DataFrame({
                "Sample #": [f"S{i + 1}" for i in range(len(rows))],
                "Absorbance": [v for _, v in rows],
                "Concentration": [None if v is None else round(predict(v), 3) for _, v in rows],
                "Status": [status(s, v) for s, v in rows],
            })
            st.dataframe(bdf, width="stretch", hide_index=True)
            st.download_button("⬇️ تحميل النتائج CSV", bdf.to_csv(index=False).encode("utf-8-sig"),
                               "batch_results.csv", "text/csv")


# ══════════════════════ نتائج Natural spline ══════════════════════
if res is not None and res["method"] == M_SPLINE:
    x, y, sp = res["x"], res["y"], res["spline"]
    t1, t2 = st.tabs(["📊 النتائج", "🔍 Sample Simulator"])
    with t1:
        st.info("المنحنى بيعدّي على كل Standard بالظبط (R² = 1 دايمًا). "
                "مفيش Par A–D واحدة تتكتب في الجهاز — لكل قطعة معادلتها.")
        a, b, c, d, k = sp
        seg = pd.DataFrame({
            "من Abs": np.round(k[:-1], 4), "إلى Abs": np.round(k[1:], 4),
            "A": np.round(a, 4), "B": np.round(b, 4), "C": np.round(c, 4), "D": np.round(d, 4),
        })
        st.write("#### معادلة كل قطعة:  Conc = A + B·dx + C·dx² + D·dx³  (dx = Abs − من Abs)")
        st.dataframe(seg, width="stretch", hide_index=True)
        xs = np.linspace(min(x), max(x), 300)
        show(curve_plot(x, y, xs, [calib.predict_spline(sp, v)[0] for v in xs], "Natural Cubic Spline"))
        mono_warning(res.get("mono"))
    with t2:
        mono_warning(res.get("mono"))
        simulator(lambda v: calib.predict_spline(sp, v)[0], x, res.get("mono"))

# ══════════════════════ نتائج Monotone PCHIP ══════════════════════
if res is not None and res["method"] == M_PCHIP:
    x, y, pm = res["x"], res["y"], res["pchip"]
    t1, t2 = st.tabs(["📊 النتائج", "🔍 Sample Simulator"])
    with t1:
        st.info("PCHIP: المنحنى بيعدّي على كل Standard بالظبط، ولو الـ Standards نفسها طالعة على طول "
                "فالمنحنى بينهم مضمون ما يرجعش لورا (كل تركيز ليه امتصاصية واحدة). "
                "مفيش Par A–D تتكتب في الجهاز — استخدمه للحساب من هنا.")
        xs = np.linspace(min(x), max(x), 300)
        show(curve_plot(x, y, xs, [calib.predict_pchip(pm, v) for v in xs], "Monotone PCHIP"))
        if res.get("mono") and not res["mono"]["ok"]:
            st.error("🚨 الـ Standards نفسها مش مترتبة في اتجاه واحد (تركيز أعلى بامتصاصية أقل) — "
                     "راجع الأرقام؛ ولا طريقة هتطلع منحنى سليم من نقاط كده.")
    with t2:
        simulator(lambda v: calib.predict_pchip(pm, v), x, res.get("mono"))

# ══════════════════════ نتائج Cubic Par A–D ══════════════════════
if res is not None and res["method"] == M_CUBIC:
    x, y, coeffs = res["x"], res["y"], res["coeffs"]
    par_a, par_b, par_c, par_d = coeffs
    y_pred = np.polyval(coeffs, x)
    r2 = calib.compute_r2(y, y_pred)
    res_pct = calib.residual_pct(y, y_pred)
    max_res = calib.max_residual_pct(y, y_pred)
    r2_lin = calib.linearity_r2(x, y)
    dof = calib.fit_dof(len(x))
    grade, grade_color, grade_desc = calib.validation_score(r2, max_res, r2_lin, dof)
    if not res["mono"]["ok"]:
        grade, grade_color, grade_desc = "🔴 Failed", "#dc3545", "المنحنى بيرجع لورا — راجع الـ Standards"

    # ── جاهزة ولا لأ؟ فوق التبويبات عشان تبان قبل ما المعاملات تتنقل للجهاز
    ready_box = st.container()
    with st.expander("🧪 نتيجة الكنترول بعد المعايرة", expanded=True):
        st.caption("شغّل الكنترول بالمعايرة دي واكتب الـ Abs بتاعته وحدوده من ورقته.")
        control_rows, control_problems = control_inputs(st.session_state.get("calc_no", 0))
        controls = calib.check_controls(coeffs, control_rows)
        for p in control_problems:
            st.warning(p)
        for c in controls:
            (st.success if c["ok"] else st.error)(
                f"{'✅' if c['ok'] else '❌'} {c['name']}: {c['conc']:.3f} (المقبول {c['low']:g} → {c['high']:g})")
    unseen = calib.unseen_standards(x, y, control_rows)
    unseen_names = "، ".join(f"Std {i + 1}" for i in unseen)
    ready, ready_color, ready_why = calib.readiness(grade, res["mono"]["ok"], unseen, controls)
    with ready_box:
        st.markdown(f"""<div style='padding:12px 18px; border-radius:12px; margin-bottom:8px;
                        background-color:{ready_color}22; border:2px solid {ready_color}'>
                        <h3 style='color:{ready_color}; margin:0'>{ready}</h3>
                        <p style='margin:4px 0 0 0'>{"<br>".join(ready_why)}</p></div>""", unsafe_allow_html=True)

    if res["zero"]:
        st.caption("ℹ️ نقطة (0,0) اتشالت من تركيب المنحنى (زي الجهاز).")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 النتائج", "🏆 Validation Score", "⚠️ Outlier Detection",
        "🔄 Delta Check", "🗂️ Archive", "🔍 Sample Simulator"])

    with tab1:
        st.write("### المعاملات (تتكتب في الجهاز):")
        st.latex(r"\text{Conc} = A \cdot \text{Abs}^3 + B \cdot \text{Abs}^2 + C \cdot \text{Abs} + D")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Par A", f"{par_a:.4f}")
        c2.metric("Par B", f"{par_b:.4f}")
        c3.metric("Par C", f"{par_c:.4f}")
        c4.metric("Par D", f"{par_d:.4f}")
        st.caption(f"بدقة 6 أرقام: A={par_a:.6f} · B={par_b:.6f} · C={par_c:.6f} · D={par_d:.6f} · R²={r2:.6f}")
        if len(x) == 4:
            st.success("✅ 4 نقاط فعّالة — المعاملات دي بتطابق اللي بيطلّعه جهاز BK-280.")

        xs = np.linspace(min(x), max(x), 300)

        def _res_lines(ax):
            for i in range(len(x)):
                ax.plot([x[i], x[i]], [y[i], y_pred[i]], "gray", linestyle=":", linewidth=1)
        show(curve_plot(x, y, xs, np.polyval(coeffs, xs), "Calibration Curve (Cubic)", _res_lines))
        mono_warning(res.get("mono"))
        at_zero, low_ok = calib.low_end(coeffs, x)
        if low_ok:
            st.caption(f"عند Abs = 0 المعادلة بتدّي {at_zero:.3f} (Par D) — ده أقل تركيز يقدر يطلع.")
        else:
            st.warning("⚠️ تحت أول Standard المعادلة بتنزل تحت الصفر أو بترجع لورا "
                       f"(عند Abs = 0 بتدّي {at_zero:.3f}) — العينات الواطية هناك مش موثوقة.")
        turn = calib.high_end(coeffs, x)
        if turn is not None:
            st.warning(f"⚠️ فوق آخر Standard المعادلة بترجع لورا من عند Abs = {turn:.3f}: عينة أعلى من كده "
                       "بتطلع بتركيز أقل من الحقيقي، وممكن سالب. اكتب أعلى حد للتحليل في الجهاز = "
                       f"{float(max(y)):g}، وأي عينة فوقه تتخفف.")

        st.write("#### جدول المتبقيات (Residuals):")
        st.dataframe(pd.DataFrame({
            "Standard #": [f"Std {i + 1}" for i in range(len(x))],
            "Absorbance": np.round(x, 4), "Actual Conc": np.round(y, 3),
            "Fitted Conc": np.round(y_pred, 3), "Residual": np.round(y - y_pred, 4),
            "Residual %": [("—" if np.isnan(r) else f"{r:.2f}") for r in res_pct],
        }), width="stretch", hide_index=True)

        st.write("---")
        st.write("### 📊 One Point End Analysis")
        opf = calib.one_point_factor(x, y)
        if opf is None:
            st.info("محتاج نقطتين موجبتين على الأقل.")
        else:
            x_nz, y_nz, factors, mean_k, cv = opf
            st.dataframe(pd.DataFrame({"Absorbance": np.round(x_nz, 4), "Concentration": np.round(y_nz, 2),
                                       "Factor K (Conc/Abs)": np.round(factors, 2)}),
                         width="stretch", hide_index=True)
            f1, f2, f3 = st.columns(3)
            f1.metric("Mean K", f"{mean_k:.2f}")
            f2.metric("CV%", f"{cv:.2f}%")
            if cv <= calib.ONE_POINT_CV:
                f3.metric("الحكم", "✅ ينفع", delta="One Point OK")
                st.success(f"✅ يمكن استخدام One Point End — `Concentration = Absorbance × {mean_k:.2f}`")
            else:
                f3.metric("الحكم", "❌ لا ينفع", delta=f"CV = {cv:.2f}%")
                st.error(f"❌ الفاكتور غير ثابت (CV = {cv:.2f}%) — لازم Cubic Fit.")

    with tab2:
        st.write("### 🏆 Calibration Validation Score")
        st.caption("الدرجة دي بتقول المنحنى قريب قد إيه من النقاط، ومش بتقول إن النقاط نفسها مقروءة صح. "
                   "الحكم على الاستخدام هو المربع اللي فوق التبويبات.")
        st.markdown(f"""<div style='text-align:center; padding:20px; border-radius:12px;
                        background-color:{grade_color}22; border:2px solid {grade_color}'>
                        <h1 style='color:{grade_color}; margin:0'>{grade}</h1>
                        <p style='font-size:18px'>{grade_desc}</p></div>""", unsafe_allow_html=True)
        if dof <= 0:
            st.caption("ملاحظة: مع 4 نقاط بالظبط المنحنى بيعدّي عليهم كلهم، فـ R² = 1 والانحراف = 0 دايمًا "
                       "(درجات الحرية = 0) — عشان كده الحكم «Not assessable». "
                       "الحكم الحقيقي هنا من الـ Linearity والـ Delta check والـ Controls.")
        if not res["mono"]["ok"]:
            st.error("🚨 المنحنى مش Monotonic جوه نطاق المعايرة — شوف التحذير في تبويب النتائج.")
        v1, v2, v3 = st.columns(3)
        v1.metric("R² (Cubic Fit)", f"{r2:.6f}")
        v2.metric("Max Residual %", f"{max_res:.2f}%")
        v3.metric("Linearity (R² Linear)", f"{r2_lin:.6f}")
        st.dataframe(pd.DataFrame({
            "المعيار": ["R² (Cubic)", "Max Residual %", "Linearity R²"],
            "القيمة الحالية": [f"{r2:.6f}", f"{max_res:.2f}%", f"{r2_lin:.6f}"],
            "Excellent": ["≥ 0.9999", "≤ 1%", "≥ 0.999"], "Good": ["≥ 0.999", "≤ 3%", "≥ 0.995"],
            "Acceptable": ["≥ 0.99", "≤ 5%", "أقل من كده"], "Failed": ["< 0.99", "> 5%", "—"],
        }), width="stretch", hide_index=True)
        clash = name_clash(res["of"])
        if clash:
            st.error(f"«{cal_name}» اسم معايرة لتحليل تاني. غيّر اسم المعايرة فوق عشان دي ماتتحفظش باسم مش بتاعها.")
        if st.button("💾 حفظ هذه المعايرة في الأرشيف", key="save_archive", disabled=clash) and not clash:
            entry = {
                "test": test_name,
                "name": cal_name or f"{test_name or 'Calibration'} {now():%Y-%m-%d %H:%M}",
                "timestamp": f"{now():%Y-%m-%d %H:%M:%S}",
                "par_a": round(float(par_a), 6), "par_b": round(float(par_b), 6),
                "par_c": round(float(par_c), 6), "par_d": round(float(par_d), 6),
                "r2": round(r2, 6), "max_residual_pct": round(max_res, 2),
                "r2_lin": round(r2_lin, 6), "grade": grade, "ready": ready, "n_points": int(len(x)),
                "controls": " | ".join(f"{c['name']} {c['conc']:.3f} ({c['low']:g}–{c['high']:g}) "
                                       f"{'✅' if c['ok'] else '❌'}" for c in controls),
                "standards": " | ".join(f"{a:g}→{c:g}" for a, c in zip(x, y)),
            }
            if keep([entry]):
                st.success(f"✅ تم حفظ '{entry['name']}' في الأرشيف الدايم.")
            elif not STORE:
                st.success(f"✅ تم حفظ '{entry['name']}' — نزّل ملف الأرشيف من تبويب Archive عشان ما يضيعش.")

    with tab3:
        st.write("### ⚠️ Auto Outlier Detection")
        thr = st.slider("حد الشذوذ (%)", min_value=5, max_value=30, value=15, step=1)
        outliers = calib.detect_outliers(x, y, coeffs, thr)
        if dof <= 0:
            st.info("⚪ مع 4 نقاط المنحنى بيعدّي عليهم كلهم، فمفيش نقطة ممكن تبان شاذة هنا حتى لو غلط. "
                    "زوّد Standard خامس، أو قارن بالمعايرة القديمة من تبويب Delta Check.")
        elif not outliers:
            if unseen:
                st.info(f"مفيش نقطة شاذة ظاهرة، بس {unseen_names} ما يبانش هنا حتى لو مقروء غلط: "
                        "المنحنى بيلف نفسه عليه. كرر قراءته.")
            else:
                st.success("✅ لا توجد نقاط شاذة — كل الـ Standards ضمن الحدود.")
        else:
            st.warning(f"⚠️ تم اكتشاف {len(outliers)} نقطة شاذة!")
            for idx, pct in outliers:
                st.error(f"🔴 **Standard #{idx + 1}** — Abs: {x[idx]:.4f} | Conc: {y[idx]:.3f} | "
                         f"Deviation: **{pct:.1f}%** ← Re-run")
        out_idx = [o[0] for o in outliers]
        xs = np.linspace(min(x), max(x), 300)

        def _band(ax):
            ys = np.polyval(coeffs, xs)
            ax.fill_between(xs, ys * (1 - thr / 100), ys * (1 + thr / 100), alpha=0.1, color="green",
                            label=f"±{thr}% tolerance")
            for i in out_idx:
                ax.scatter(x[i], y[i], color="red", marker="X", s=150, zorder=6)
                ax.annotate(f"Std#{i + 1}", (x[i], y[i]), textcoords="offset points", xytext=(8, 8),
                            color="red", fontsize=9)
        show(curve_plot(x, y, xs, np.polyval(coeffs, xs), "Outlier Detection", _band))

    with tab4:
        st.write("### 🔄 Delta Check — مقارنة المعايرة الجديدة بالقديمة")
        prev = st.session_state.prev_coeffs
        if prev is None:
            skipped = st.session_state.skipped
            if skipped:
                was, is_ = skipped["of"]["test"], res["of"]["test"]
                st.info("ℹ️ الحساب اللي فات كان " + (f"لتحليل {was}" if was and is_ else "بتركيزات Standards تانية")
                        + "، فماتقارنش بيه.")
                if not (was and is_) and st.button("ده نفس التحليل، قارن بيه", key="same_test"):
                    st.session_state.prev_coeffs, st.session_state.prev_of = skipped["coeffs"], res["of"]
                    st.session_state.skipped = None
                    st.rerun()
            st.info("ℹ️ مفيش معايرة سابقة للتحليل ده. احسب تاني بعد تعديل البيانات، أو دخّل المعاملات القديمة:")
            m1, m2, m3, m4 = st.columns(4)
            ma = m1.number_input("Par A (قديم)", format="%.6f", key="man_a")
            mb = m2.number_input("Par B (قديم)", format="%.6f", key="man_b")
            mc = m3.number_input("Par C (قديم)", format="%.6f", key="man_c")
            md = m4.number_input("Par D (قديم)", format="%.6f", key="man_d")
            if st.button("تطبيق المعاملات القديمة", key="apply_prev"):
                if not any((ma, mb, mc, md)):
                    st.error("اكتب المعاملات القديمة الأول.")
                    st.stop()
                st.session_state.prev_coeffs = np.array([ma, mb, mc, md])
                st.session_state.prev_name = "معاملات مكتوبة يدوي"
                st.session_state.prev_of = res["of"]
                st.rerun()
            # معايرات التحليل ده بس، والأحدث الأول
            _arch = [a for a in reversed(st.session_state.archive) if calib.same_test(calib.entry_test(a), res["of"])]
            if st.session_state.archive and not _arch:
                st.caption("مفيش في الأرشيف معايرة للتحليل ده.")
            if _arch:
                pick = st.selectbox("أو اختار معايرة لنفس التحليل من الأرشيف:", range(len(_arch)), key="prev_pick",
                                    format_func=lambda i: f"{_arch[i]['name']} — {_arch[i]['timestamp']}")
                if st.button("قارن بيها", key="apply_arch"):
                    st.session_state.prev_coeffs = np.array([float(_arch[pick][f"par_{c}"]) for c in "abcd"])
                    st.session_state.prev_name = str(_arch[pick]["name"])
                    st.session_state.prev_of = {"test": res["of"]["test"], "conc":
                                                calib.entry_test(_arch[pick])["conc"] or res["of"]["conc"]}
                    st.rerun()
        else:
            st.caption(f"المقارنة مع: {st.session_state.prev_name or 'الحساب اللي قبل ده'}")
            old_conc = (st.session_state.prev_of or {}).get("conc") or []
            if old_conc and not calib.same_standards(old_conc, res["of"]["conc"]):
                st.warning(f"⚠️ تركيزات الـ Standards غير اللي في معايرة {test_name} القديمة. لو ده تحليل تاني، "
                           "غيّر اسم التحليل فوق واحسب من جديد.")
            limit = st.slider("أقصى فرق مسموح في التركيز (%)", 3, 30, int(calib.DRIFT_THRESHOLD), key="drift_limit")
            deltas = calib.delta_conc(prev, coeffs, x)
            st.dataframe(pd.DataFrame({
                "Absorbance": [f"{d[0]:.4f}" for d in deltas],
                "التركيز بالقديمة": [f"{d[1]:.3f}" for d in deltas],
                "التركيز بالجديدة": [f"{d[2]:.3f}" for d in deltas],
                "الفرق %": [f"{d[3]:+.1f}%" for d in deltas],
            }), width="stretch", hide_index=True)
            st.caption("المقارنة بالتركيز مش بأرقام Par A–D: الأرقام دي بتتحرك عشرات في المية مع فرق بسيط جدًا "
                       "في الامتصاصية، والنتيجة ما بتتغيرش.")
            max_drift = max(abs(d[3]) for d in deltas)
            if max_drift > limit:
                st.error(f"🚨 **Calibration Drift!** أقصى فرق في التركيز **{max_drift:.1f}%** "
                         f"(الحد {limit}%)\n\n- راجع الـ Reagent Lot\n"
                         "- راجع صلاحية الـ Standards\n- راجع درجة حرارة التحليل")
            else:
                st.success(f"✅ لا يوجد Drift معتد به — أقصى فرق في التركيز {max_drift:.1f}%")
            xs = np.linspace(min(x), max(x), 300)

            def _prev(ax):
                ax.plot(xs, np.polyval(prev, xs), "b--", linewidth=2, label="Previous")
            show(curve_plot(x, y, xs, np.polyval(coeffs, xs), "Delta Check — Curve Comparison", _prev))
            if st.button("🔄 مسح المعايرة القديمة", key="clear_prev"):
                st.session_state.prev_coeffs = None
                st.session_state.prev_name = ""
                st.session_state.prev_of = None
                st.rerun()

    with tab5:
        st.write("### 🗂️ Archive")
        st.caption("الأرشيف محفوظ على GitHub وبيفتح لوحده كل مرة." if STORE else
                   "الأرشيف بيتمسح لما الصفحة تتقفل — نزّله كملف JSON وارفعه تاني المرة الجاية.")
        up = st.file_uploader("📤 رفع ملف أرشيف (JSON)", type=["json"], key="arch_up")
        if up is not None and st.button("دمج الملف مع الأرشيف", key="arch_merge"):
            try:
                data = json.loads(up.getvalue().decode("utf-8"))
                have = {(a["name"], a["timestamp"]) for a in st.session_state.archive}
                new = [a for a in data if (a.get("name"), a.get("timestamp")) not in have
                       and calib.is_archive_entry(a)]
                for a in new:
                    a.setdefault("name", "بدون اسم")
                    a.setdefault("timestamp", "")
                keep(new)
                st.success(f"✅ اتضاف {len(new)} معايرة.")
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                st.error(f"الملف مش أرشيف صالح: {e}")
        arch = st.session_state.archive
        if not arch:
            st.info("لا يوجد أرشيف بعد. احفظ المعايرات من تبويب Validation Score.")
        else:
            adf = pd.DataFrame(arch)
            st.dataframe(adf, width="stretch", hide_index=True)
            # رسم معاملات كل تحليل لوحده: خط واحد لـ Ferritin و CRP مع بعض مالوش معنى
            groups = []
            for a in arch:
                of = calib.entry_test(a)
                home = next((g for g in groups if calib.same_test(g[0], of)), None)
                if home:
                    home[1].append(a)
                else:
                    groups.append((of, [a]))
            shown = arch
            if len(groups) > 1:
                mine = next((i for i, g in enumerate(groups) if calib.same_test(g[0], res["of"])), 0)
                g = st.selectbox("رسم معاملات تحليل:", range(len(groups)), index=mine, key="arch_test",
                                 format_func=lambda i: groups[i][0]["test"] or str(groups[i][1][0]["name"]))
                shown = groups[g][1]
            names = [str(a["name"])[:12] for a in shown]
            fig, axes = plt.subplots(2, 2, figsize=(12, 7))
            for i, (p, colr) in enumerate(zip(["par_a", "par_b", "par_c", "par_d"],
                                              ["blue", "red", "green", "purple"])):
                ax = axes[i // 2][i % 2]
                ax.plot(range(len(shown)), [a[p] for a in shown], "o-", color=colr, linewidth=2)
                ax.set_xticks(range(len(shown)))
                ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
                ax.set_title(f"Par {p[-1].upper()} over time")
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            show(fig)
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ الأرشيف JSON (للرفع تاني)", json.dumps(arch, ensure_ascii=False, indent=2),
                               "calibration_archive.json", "application/json")
            d2.download_button("⬇️ الأرشيف CSV (Excel)", adf.to_csv(index=False).encode("utf-8-sig"),
                               "calibration_archive.csv", "text/csv")
            if not STORE and st.button("🗑️ مسح الأرشيف كله", key="arch_clear"):
                st.session_state.archive = []
                st.rerun()

    with tab6:
        mono_warning(res.get("mono"))
        simulator(lambda v: float(np.polyval(coeffs, v)), x, res.get("mono"))

# ══════════════════════ الفوتر ══════════════════════
st.markdown("---")
st.markdown("<div style='text-align:center; padding:10px 0 20px 0;'>"
            "<p style='margin:4px 0; font-weight:bold;'>🧪 Orange Calibration Tool</p>"
            "<p style='margin:4px 0;'>Developed by Dr / Hussein Ali 2026 For "
            "<span style='color:#E07B00; font-weight:bold;'>Orange Lab</span> 🍊</p></div>",
            unsafe_allow_html=True)
