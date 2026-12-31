"""معايرة تحليل ما تتقارنش بمعايرة تحليل تاني، وما تتحفظش باسمه (31 ديسمبر).

الأرقام كلها متألفة."""
import numpy as np
import pandas as pd
import pytest
from test_app_smoke import CALC, _FAKE, fresh, run  # noqa: F401

import calib

FERRITIN = pd.DataFrame({"Absorbance": [0.0, 0.0104, 0.04, 0.0798, 0.1565], "Concentration": [0.0, 5, 18.1, 41.4, 97.3]})
FERRITIN2 = FERRITIN.assign(Absorbance=[0.0, 0.0106, 0.041, 0.081, 0.158])
CRP = pd.DataFrame({"Absorbance": [0.0, 0.05, 0.16, 0.31, 0.6], "Concentration": [0.0, 6, 20, 40, 80]})
NEW_LOT = pd.DataFrame({"Absorbance": [0.0, 0.0125, 0.045, 0.085, 0.165], "Concentration": [0.0, 6.1, 20.5, 44, 103]})


def drift(st):
    return [e for e in st.errors if "Drift" in e]


@pytest.mark.parametrize("names", [("", ""), ("Ferritin", "CRP"), ("Ferritin", ""), ("", "CRP")])
def test_another_test_is_not_a_drift(names):
    run({CALC: True, "editor": FERRITIN, "test_name": names[0]})
    st = run({CALC: True, "editor": CRP, "test_name": names[1]})
    assert st.session_state["prev_coeffs"] is None and not drift(st)


def test_the_old_calibration_of_the_first_test_is_dropped_when_the_test_changes():
    run({CALC: True, "editor": FERRITIN})
    st = run({CALC: True, "editor": FERRITIN2})
    assert st.session_state["prev_coeffs"] is not None
    st = run({CALC: True, "editor": CRP})
    assert st.session_state["prev_coeffs"] is None and not drift(st)


def test_the_same_test_is_still_compared():
    run({CALC: True, "editor": FERRITIN, "test_name": "Ferritin"})
    old = _FAKE.session_state["result"]["coeffs"]
    st = run({CALC: True, "editor": FERRITIN.assign(Absorbance=FERRITIN["Absorbance"] * 0.8), "test_name": " ferritin"})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], old)
    assert drift(st)


def test_a_new_calibrator_lot_is_compared_by_name_with_a_note_or_on_request():
    run({CALC: True, "editor": FERRITIN, "test_name": "Ferritin"})
    st = run({CALC: True, "editor": NEW_LOT, "test_name": "Ferritin"})
    assert st.session_state["prev_coeffs"] is not None and any("تركيزات" in w for w in st.warnings)
    _FAKE.session_state.clear()
    run({CALC: True, "editor": FERRITIN})                          # من غير اسم: بيسأل
    old = _FAKE.session_state["result"]["coeffs"]
    assert run({CALC: True, "editor": NEW_LOT}).session_state["prev_coeffs"] is None
    st = run({"editor": NEW_LOT, "same_test": True})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], old)


@pytest.mark.parametrize("save_first", [True, False])
def test_the_name_of_one_test_is_not_saved_on_another(save_first):
    run({CALC: True, "editor": FERRITIN, "cal_name": "Ferritin Run#1", "save_archive": save_first})
    st = run({CALC: True, "editor": CRP, "cal_name": "Ferritin Run#1", "save_archive": True})
    assert len(st.session_state["archive"]) == int(save_first)
    assert any("لتحليل تاني" in e for e in st.errors)
    st = run({"editor": CRP, "cal_name": "CRP Run#1", "save_archive": True})
    assert st.session_state["archive"][-1]["name"] == "CRP Run#1"
    st = run({CALC: True, "editor": FERRITIN2, "cal_name": "Ferritin Run#1", "save_archive": True})
    assert st.session_state["archive"][-1]["name"] == "Ferritin Run#1"           # نفس التحليل: عادي


def test_the_test_name_is_kept_and_may_be_written_after_the_calculation():
    run({CALC: True, "editor": CRP})
    st = run({"editor": CRP, "test_name": "CRP", "save_archive": True})
    a = st.session_state["archive"][-1]
    assert a["test"] == "CRP" and a["name"].startswith("CRP 20")
    st = run({"editor": CRP, "test_name": "Ferritin", "save_archive": True})     # اتغيّر من غير حساب
    assert len(st.session_state["archive"]) == 1


def test_the_archive_offers_the_same_test_only():
    run({CALC: True, "editor": FERRITIN, "test_name": "Ferritin", "save_archive": True})
    fer = _FAKE.session_state["result"]["coeffs"]
    run({CALC: True, "editor": CRP, "test_name": "CRP", "save_archive": True})
    st = run({"editor": CRP, "test_name": "CRP", "apply_arch": True})
    np.testing.assert_allclose(st.session_state["prev_coeffs"], st.session_state["result"]["coeffs"], atol=1e-6)
    assert not np.allclose(fer, st.session_state["prev_coeffs"])


def test_old_archive_lines_have_no_test_name():
    old = {"standards": "0.0104→5 | 0.04→18.1 | 0.0798→41.4 | 0.1565→97.3"}
    of = calib.entry_test(old)
    assert of == {"test": "", "conc": [5, 18.1, 41.4, 97.3]}
    assert calib.same_test(of, {"test": "Ferritin", "conc": [5, 18.1, 41.4, 97.3]})
    assert not calib.same_test(of, {"test": "CRP", "conc": [6, 20, 40, 80]})
    assert calib.entry_test({}) == {"test": "", "conc": []}
