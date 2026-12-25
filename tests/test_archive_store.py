import base64
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import archive_store as st  # noqa: E402


class R:
    def __init__(self, code, body=None):
        self.status_code, self._b = code, body

    def json(self):
        return self._b


class GitHub:
    """GitHub وهمي: ملف واحد بـ sha، وممكن حد تاني يحفظ قبلنا بلحظة."""
    def __init__(self, monkeypatch, text=None):
        self.text, self.before_put = text, []
        monkeypatch.setattr(st.requests, "get", self.get)
        monkeypatch.setattr(st.requests, "put", self.put)

    def sha(self):
        return None if self.text is None else str(hash(self.text))

    def get(self, *a, **k):
        return R(404) if self.text is None else R(200, {"content": base64.b64encode(self.text.encode()).decode(), "sha": self.sha()})

    def put(self, url, json=None, **k):
        if self.before_put:
            self.text = self.before_put.pop()
        if json.get("sha") != self.sha():
            return R(409 if json.get("sha") else 422)
        self.text = base64.b64decode(json["content"]).decode()
        return R(200)


def e(name):
    return {"name": name, "timestamp": "t", "par_a": 1, "par_b": 1, "par_c": 1, "par_d": 1, "r2": 1}


def test_first_save_creates_the_file(monkeypatch):
    gh = GitHub(monkeypatch)
    a = st.Archive("t", "o/r")
    assert a.load() == [] and len(a.add([e("فيرتين")])) == 1
    assert json.loads(gh.text)[0]["name"] == "فيرتين"


@pytest.mark.parametrize("start", [None, json.dumps([e("old")])])
def test_two_phones_at_once_keep_both(monkeypatch, start):
    gh = GitHub(monkeypatch, start)
    gh.before_put = [json.dumps((json.loads(start) if start else []) + [e("other")])]
    names = {r["name"] for r in st.Archive("t", "o/r").add([e("mine")])}
    assert {"other", "mine"} <= names and (start is None or "old" in names)


def test_same_calibration_is_saved_once(monkeypatch):
    GitHub(monkeypatch, json.dumps([e("a")]))
    assert len(st.Archive("t", "o/r").add([e("a")])) == 1


def test_an_unreadable_file_is_never_overwritten(monkeypatch):
    gh = GitHub(monkeypatch, "not json")
    with pytest.raises(st.ArchiveError):
        st.Archive("t", "o/r").add([e("a")])
    assert gh.text == "not json"


def test_refused_token(monkeypatch):
    monkeypatch.setattr(st.requests, "get", lambda *a, **k: R(401))
    with pytest.raises(st.ArchiveError, match="التوكن"):
        st.Archive("t", "o/r").load()


def test_a_double_tap_is_one_calibration(monkeypatch):
    GitHub(monkeypatch)
    a = st.Archive("t", "o/r")
    first = {**e("Run 1"), "timestamp": "2026-12-25 10:00:00", "standards": "0.1→5"}
    a.add([first])
    assert len(a.add([{**first, "timestamp": "2026-12-25 10:00:02"}])) == 1
    assert len(a.add([{**first, "timestamp": "2026-12-25 10:00:03", "par_a": 2}])) == 2, "a new fit was dropped"
    assert len(a.add([{**first, "timestamp": "2026-12-25 11:00:00"}])) == 3, "a later save was dropped"
