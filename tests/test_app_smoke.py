"""Smoke test: بيشغّل streamlit_app.py من أوله لآخره بـ Streamlit وهمي،
في الطريقتين ومع ضغط كل الأزرار، عشان يمسك أي خطأ في الواجهة."""
import os
import runpy
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "streamlit_app.py")


class _Stop(Exception):
    pass


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):          # col.metric(...) / col.button(...)
        return getattr(_FAKE, name)


class _State(dict):
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


class FakeSt(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = _State()
        self.secrets = {}
        self.cfg = {}
        self.errors, self.warnings, self.tables, self.files = [], [], [], {}

    def _v(self, label, key, default):
        return self.cfg.get(key, self.cfg.get(label, default))

    def set_page_config(self, **k): pass
    def markdown(self, *a, **k): pass
    write = title = info = success = caption = latex = subheader = markdown
    def error(self, msg, *a, **k): self.errors.append(msg)
    def warning(self, msg, *a, **k): self.warnings.append(msg)
    def metric(self, *a, **k): pass
    def dataframe(self, df=None, *a, **k): self.tables.append(df)
    def pyplot(self, fig, *a, **k): pass
    def download_button(self, label, data=None, name=None, *a, **k):
        self.files[name] = data
        return False
    def file_uploader(self, label, key=None, **k): return self._v(label, key, None)
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Ctx() for _ in range(n)]
    def container(self, *a, **k): return _Ctx()
    def expander(self, *a, **k): return _Ctx()
    def tabs(self, names): return [_Ctx() for _ in names]
    def stop(self): raise _Stop()
    def rerun(self): raise _Stop()
    def radio(self, label, options, key=None, **k): return self._v(label, key, options[0])
    def button(self, label, key=None, **k): return bool(self._v(label, key, False))
    def text_input(self, label, key=None, **k): return self._v(label, key, "")
    def text_area(self, label, key=None, **k): return self._v(label, key, "")
    def number_input(self, label, key=None, value=0.0, **k): return self._v(label, key, value)
    def selectbox(self, label, options, key=None, **k): return self._v(label, key, list(options)[0])
    def slider(self, label, lo=None, hi=None, value=None, key=None, **k): return self._v(label, key, value)
    def data_editor(self, df, key=None, **k): return self._v("editor", key, df)


_FAKE = FakeSt()


def run(cfg):
    _FAKE.cfg = cfg
    _FAKE.errors, _FAKE.warnings, _FAKE.tables, _FAKE.files = [], [], [], {}
    sys.modules["streamlit"] = _FAKE
    sys.path.insert(0, ROOT)
    try:
        runpy.run_path(APP, run_name="__main__")
    except _Stop:
        pass
    return _FAKE


@pytest.fixture(autouse=True)
def fresh():
    _FAKE.session_state.clear()
    _FAKE.secrets = {}
    yield


CALC = "🔬 احسب (Calculate)"


def test_cubic_full_flow():
    st = run({CALC: True})
    r = st.session_state["result"]
    assert r["method"].startswith("Cubic") and len(r["coeffs"]) == 4
    # تاني حساب: Delta check + أرشيف + محاكي جوه/برا المدى + Batch
    st = run({CALC: True, "save_archive": True, "test_absorbance": 0.05, "batch_calc": True,
              "قيم Absorbance (كل قيمة في سطر):": "0.02\n0.3\n0.1"})
    assert st.session_state["prev_coeffs"] is None          # نفس الأرقام = مفيش معايرة قديمة
    assert len(st.session_state["archive"]) == 1
    st = run({"test_absorbance": 0.5})                      # Extrapolation
    # الرسالة الوحيدة المتوقعة: One-point CV عالي (بيانات Vit-D مش خطية) — مش خطأ في البرنامج
    assert all("الفاكتور غير ثابت" in e for e in st.errors)


def test_spline_flow():
    st = run({"method": "Natural spline — قطع بين النقاط (Vit-D)", CALC: True,
              "test_absorbance": 0.06, "batch_calc": True,
              "قيم Absorbance (كل قيمة في سطر):": "0.01\n0.2"})
    r = st.session_state["result"]
    assert r["method"].startswith("Natural") and len(r["x"]) == 5
    assert not st.errors


def test_switch_method_asks_to_recalculate():
    run({CALC: True})
    st = run({"method": "Natural spline — قطع بين النقاط (Vit-D)"})
    assert st.session_state["result"]["method"].startswith("Cubic")   # ما اتحسبش لوحده
    assert not st.errors


def test_bad_input_shows_error_not_crash():
    import pandas as pd
    bad = pd.DataFrame({"Absorbance": [0.0, 0.1, 0.1], "Concentration": [0.0, 5, "x"]})
    st = run({CALC: True, "editor": bad})
    assert st.errors and st.session_state["result"] is None


def test_manual_previous_and_clear():
    run({CALC: True})
    st = run({"man_a": 1.0, "man_b": 2.0, "man_c": 3.0, "man_d": 4.0, "apply_prev": True})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], [1, 2, 3, 4])
    st = run({"clear_prev": True})
    assert st.session_state["prev_coeffs"] is None


def test_login_only_when_secrets_set():
    _FAKE.secrets = {"allowed_emails": {"emails": ["a@lab.com"]}, "app": {"password": "p"}}
    st = run({CALC: True})
    assert st.session_state["authenticated"] is False and st.session_state.get("result") is None
    st = run({"login_email": "A@lab.com ", "login_pass": "p", "دخول ▶": True})
    assert st.session_state["authenticated"] is True


def test_archive_clear():
    run({CALC: True, "save_archive": True})
    st = run({"arch_clear": True})
    assert st.session_state["archive"] == []


class _Up:
    def __init__(self, b): self.b = b
    def getvalue(self): return self.b


def test_archive_upload_merge_and_bad_file():
    import json
    run({CALC: True, "save_archive": True})
    good = [{"name": "Old run", "timestamp": "2026-01-01 10:00:00", "par_a": 1, "par_b": 2,
             "par_c": 3, "par_d": 4, "r2": 1, "max_residual_pct": 0, "r2_lin": 1,
             "grade": "x", "n_points": 4}]
    st = run({"arch_up": _Up(json.dumps(good).encode()), "arch_merge": True})
    assert len(st.session_state["archive"]) == 2
    st = run({"arch_up": _Up(json.dumps(good).encode()), "arch_merge": True})   # مفيش تكرار
    assert len(st.session_state["archive"]) == 2
    st = run({"arch_up": _Up(b"not json"), "arch_merge": True})
    assert st.errors and len(st.session_state["archive"]) == 2
    st = run({"arch_up": _Up(b'{"a": 1}'), "arch_merge": True})                 # JSON مش قايمة
    assert st.errors


def _bad_df():
    import pandas as pd
    return pd.DataFrame({"Absorbance": [0.0, 0.05, 0.2, 0.5, 0.9, 1.0],
                         "Concentration": [0.0, 10, 40, 100, 300, 600]})


def test_non_monotonic_cubic_warns_and_flags_samples():
    st = run({CALC: True, "editor": _bad_df()})
    assert not st.session_state["result"]["mono"]["ok"]
    assert any("Monotonic" in e for e in st.errors)
    lo, hi = st.session_state["result"]["mono"]["bad_ranges"][0]
    st = run({"test_absorbance": (lo + hi) / 2, "editor": _bad_df()})
    assert any("Non-monotonic" in e for e in st.errors)


def test_pchip_flow_on_bad_data_has_no_warning():
    st = run({"method": "Monotone — PCHIP (منحنى ما بيرجعش لورا)", CALC: True, "editor": _bad_df(),
              "test_absorbance": 0.6, "batch_calc": True,
              "قيم Absorbance (كل قيمة في سطر):": "0.1\n0.6"})
    r = st.session_state["result"]
    assert r["method"].startswith("Monotone") and r["mono"]["ok"]
    assert not st.errors


def test_four_points_grade_not_assessable_in_archive():
    st = run({CALC: True, "save_archive": True})
    assert st.session_state["archive"][-1]["grade"].startswith("⚪")


def _df(a=0.0104, c=5.0):
    import pandas as pd
    return pd.DataFrame({"Absorbance": [0.0, a, 0.04, 0.0798, 0.1565], "Concentration": [0.0, c, 18.1, 41.4, 97.3]})


def test_changed_table_hides_the_old_result():
    run({CALC: True})
    st = run({"editor": _df(c=9.0), "save_archive": True})       # من غير ما يضغط احسب
    assert st.session_state["archive"] == []


def test_new_numbers_keep_the_last_calibration_but_not_over_a_chosen_one():
    run({CALC: True})
    first = run({}).session_state["result"]["coeffs"]
    st = run({CALC: True, "editor": _df(c=5.2)})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], first)
    run({"editor": _df(c=5.2), "clear_prev": True})
    run({"editor": _df(c=5.2), "man_a": 1.0, "apply_prev": True})
    st = run({CALC: True, "editor": _df(c=5.4)})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], [1, 0, 0, 0])


def test_compare_with_an_archived_calibration():
    run({CALC: True, "save_archive": True})
    st = run({"apply_arch": True})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], st.session_state["result"]["coeffs"], atol=1e-6)


def test_a_half_filled_row_is_reported():
    st = run({CALC: True, "editor": _df(a=float("nan"))})
    assert any("خانة ناقصة" in e for e in st.errors) and st.session_state["result"] is None


@pytest.mark.parametrize("secrets", [{"app": {"password": "p"}}, {"allowed_emails": {"emails": ["a@lab.com"]}}])
def test_either_secret_alone_closes_the_app(secrets):
    _FAKE.secrets = secrets
    assert run({CALC: True}).session_state["authenticated"] is False


def test_password_alone_opens_with_the_password():
    _FAKE.secrets = {"app": {"password": "p"}}
    assert run({"login_pass": "x", "دخول ▶": True}).session_state["authenticated"] is False
    assert run({"login_pass": "p", "دخول ▶": True}).session_state["authenticated"] is True


@pytest.mark.parametrize("method", ["Natural spline — قطع بين النقاط (Vit-D)",
                                    "Monotone — PCHIP (منحنى ما بيرجعش لورا)", None])
def test_a_blank_line_does_not_move_results_to_other_samples(method):
    """5 عينات، التالتة من غير قراءة والرابعة مكتوبة غلط: S5 لازم تفضل S5 في الجدول والـ CSV."""
    import csv
    import io
    cfg = {CALC: True, "batch_calc": True, "قيم Absorbance (كل قيمة في سطر):": "0.02\n0.05\n\nabc\n0.12\n\n"}
    st = run({**cfg, **({"method": method} if method else {})})
    table = next(t for t in st.tables if "Sample #" in getattr(t, "columns", []))
    rows = list(csv.DictReader(io.StringIO(st.files["batch_results.csv"].decode("utf-8-sig"))))
    assert list(table["Sample #"]) == [r["Sample #"] for r in rows] == ["S1", "S2", "S3", "S4", "S5"]
    assert [r["Absorbance"] for r in rows] == ["0.02", "0.05", "", "", "0.12"]
    assert [bool(r["Concentration"]) for r in rows] == [True, True, False, False, True]
    assert "blank" in rows[2]["Status"] and "Not a number" in rows[3]["Status"] and "In Range" in rows[4]["Status"]
    assert any("S3" in w and "S4" not in w for w in st.warnings) and any("S4: abc" in e for e in st.errors)


def test_no_blank_line_no_message():
    st = run({CALC: True, "batch_calc": True, "قيم Absorbance (كل قيمة في سطر):": "0.02\n0.05\n\n\n"})
    assert not any("سطور فاضية" in w for w in st.warnings)
