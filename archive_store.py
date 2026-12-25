"""الأرشيف الدايم (اختياري): ملف JSON واحد في ريبو بيانات خاص على GitHub.

بيشتغل بس لو الـ Secrets فيها [archive] token و repo. من غيرهم الأرشيف زي الأول:
بيفضل طول ما الصفحة مفتوحة. كل حفظ بيقرا الملف من جديد ويضيف عليه، فموبايلين
بيحفظوا مع بعض مايمسحوش شغل بعض. مفيش بيانات مرضى في الأرشيف.
"""
import base64
import json

import requests

import calib

API = "https://api.github.com"
PATH = "data/calibrations.json"


class ArchiveError(RuntimeError):
    pass


def _key(entry):
    return (str(entry.get("name")), str(entry.get("timestamp")))


class Archive:
    def __init__(self, token, repo, branch="main", path=PATH):
        self.url = f"{API}/repos/{repo}/contents/{path}"
        self.branch = branch
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    def _call(self, method, **kw):
        try:
            r = getattr(requests, method)(self.url, headers=self.headers, timeout=15, **kw)
        except requests.RequestException as e:
            raise ArchiveError("مفيش اتصال بـ GitHub دلوقتي") from e
        if r.status_code in (401, 403):
            raise ArchiveError("GitHub رفض الدخول: راجع التوكن وصلاحيته في الـ Secrets")
        return r

    def _read(self):
        r = self._call("get", params={"ref": self.branch})
        if r.status_code == 404:
            return [], None
        if r.status_code >= 400:
            raise ArchiveError(f"GitHub رد بخطأ {r.status_code}")
        body = r.json()
        try:
            rows = json.loads(base64.b64decode(body["content"]).decode("utf-8"))
        except ValueError as e:
            raise ArchiveError("ملف الأرشيف على GitHub مش مقروء، فمش هنكتب فوقه") from e
        if not isinstance(rows, list):
            raise ArchiveError("ملف الأرشيف على GitHub مش قايمة معايرات، فمش هنكتب فوقه")
        return rows, body["sha"]

    def load(self):
        return self._read()[0]

    def add(self, entries, tries=4):
        """يضيف المعايرات الجديدة بس ويرجّع القايمة كلها بعد الحفظ."""
        for _ in range(tries):
            rows, sha = self._read()
            have = {_key(r) for r in rows}
            new = [e for e in entries if _key(e) not in have
                   and not (len(entries) == 1 and any(calib.is_same_press(r, e) for r in rows))]
            if not new:
                return rows
            rows = rows + new
            body = {"message": f"Calibration archive: +{len(new)}", "branch": self.branch,
                    "content": base64.b64encode(json.dumps(rows, ensure_ascii=False, indent=1).encode()).decode()}
            if sha:
                body["sha"] = sha
            r = self._call("put", json=body)
            if r.status_code in (409, 422):
                continue            # حد تاني حفظ في نفس اللحظة: نقرا من جديد ونضيف
            if r.status_code >= 400:
                raise ArchiveError(f"GitHub رد بخطأ {r.status_code}")
            return rows
        raise ArchiveError("فيه حد تاني بيحفظ في نفس اللحظة، جرّب تاني")
