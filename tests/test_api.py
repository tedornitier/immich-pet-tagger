import asyncio

import pytest

import api
import immich


class _FakeResponse:
    def __init__(self, status_code=200, json_body=None, text=""):
        self.status_code = status_code
        self._json_body = json_body if json_body is not None else {}
        self.text = text

    def json(self):
        return self._json_body


class _FakeAsyncClient:
    """Records every call so tests can assert on which Immich endpoints were hit."""

    def __init__(self, calls, responses, *a, **kw):
        self.calls = calls
        self.responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def _dispatch(self, method, url, **kw):
        self.calls.append((method, url, kw.get("json")))
        for key, resp in self.responses.items():
            if key in url:
                return resp
        return _FakeResponse(200)

    async def delete(self, url, **kw):
        return await self._dispatch("DELETE", url, **kw)

    async def post(self, url, **kw):
        return await self._dispatch("POST", url, **kw)

    async def put(self, url, **kw):
        return await self._dispatch("PUT", url, **kw)

    async def request(self, method, url, **kw):
        return await self._dispatch(method, url, **kw)


@pytest.fixture(autouse=True)
def reset_review_tag():
    immich.REVIEW_TAG = "Review"
    immich._review_tag_id = "tag-9"
    immich._review_tag_resolved = True
    yield
    immich.REVIEW_TAG = ""
    immich._review_tag_id = None
    immich._review_tag_resolved = False


def test_reset_pet_immich_removes_review_tag(monkeypatch, tmp_path):
    config = {"fido": {"person_id": "person-1"}}
    refs = [{"asset_id": "asset-1", "crop_idx": None, "bbox": None, "face_id": "face-1"}]

    monkeypatch.setattr(api.data, "load_config", lambda data_dir: config)
    monkeypatch.setattr(api.data, "save_config", lambda cfg, data_dir: None)
    monkeypatch.setattr(api.data, "load_pet_refs", lambda person_id, data_dir: refs if person_id == "person-1" else [])
    monkeypatch.setattr(api.data, "save_pet_refs", lambda person_id, refs, data_dir: None)
    monkeypatch.setattr(api, "PETS_DIR", tmp_path)

    calls = []
    responses = {
        "/api/people/person-1": _FakeResponse(200),
        "/api/people": _FakeResponse(201, {"id": "person-2"}),
        "/api/tags/tag-9/assets": _FakeResponse(200, []),
    }
    monkeypatch.setattr(api.httpx, "AsyncClient", lambda *a, **kw: _FakeAsyncClient(calls, responses, *a, **kw))

    asyncio.run(api.reset_pet_immich("fido"))

    untag_calls = [c for c in calls if c[0] == "DELETE" and "/api/tags/tag-9/assets" in c[1]]
    assert untag_calls == [("DELETE", f"{immich.IMMICH_URL}/api/tags/tag-9/assets", {"ids": ["asset-1"]})], (
        "reset_pet_immich must strip the review tag from every ref's asset, same as delete_pet does"
    )


def test_scan_result_running_includes_progress(tmp_path, monkeypatch):
    import state
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    monkeypatch.setattr(state, "scan_low_conf_assets", [])
    monkeypatch.setattr(state, "manual_scan_result", {
        "status": "running", "started_at": "2026-11-25T17:43:19+00:00",
        "counts": {"added": 3, "fetched": 409, "processed": 212},
    })
    r = asyncio.run(api.get_scan_result())
    assert r["total"] == 409
    assert r["processed"] == 212
    assert r["counts"]["added"] == 3


def test_scan_result_running_before_fetch_has_null_total(tmp_path, monkeypatch):
    import state
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    monkeypatch.setattr(state, "scan_low_conf_assets", [])
    monkeypatch.setattr(state, "manual_scan_result", {"status": "running", "started_at": "x", "counts": {}})
    r = asyncio.run(api.get_scan_result())
    assert r["total"] is None
    assert r["processed"] == 0


def test_scan_result_finished_has_no_progress_fields(tmp_path, monkeypatch):
    import state
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    monkeypatch.setattr(state, "scan_low_conf_assets", [])
    monkeypatch.setattr(state, "manual_scan_result", {"status": "idle", "ran_at": "x", "counts": {"fetched": 5, "processed": 5}})
    r = asyncio.run(api.get_scan_result())
    assert "total" not in r and "processed" not in r
    assert "processed" not in r["counts"]


def test_low_confidence_leaves_out_crops_assigned_as_refs(tmp_path, monkeypatch):
    """A crop assigned to a pet from the review list must not come back when the list is
    reopened or the page reloaded, and the scan counter must not count it any more, just
    like skipped and not-a-pet results."""
    import data
    import state
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    data.save_config({"Fido": {"person_id": "person-1"}, "Rex": {}, "Old": {}}, tmp_path)
    data.save_pet_refs("person-1", [{"asset_id": "two-pets", "crop_idx": None,
                                     "bbox": [0.1, 0.1, 0.4, 0.4], "face_id": "f1"}], tmp_path)
    # A pet without person_id keeps its refs under its name; a whole-photo ref there.
    data.save_pet_refs("Rex", [{"asset_id": "whole", "crop_idx": None, "bbox": None, "face_id": None}], tmp_path)
    # Legacy refs file: a plain list of asset ids, i.e. whole-photo refs without a bbox key.
    (tmp_path / "pets" / "Old").mkdir(parents=True)
    (tmp_path / "pets" / "Old" / "refs.json").write_text('["legacy"]', encoding="utf-8")
    data.save_skipped_ids(["skipped"], tmp_path)
    data.save_negatives([{"asset_id": "neg", "bbox": [0.2, 0.2, 0.6, 0.6]}], tmp_path)

    def item(aid, bbox, prob):
        return {"asset_id": aid, "bbox": bbox, "pet_name": "Fido", "prob": prob, "date": "2026-01-01"}

    monkeypatch.setattr(state, "scan_low_conf_assets", [
        item("two-pets", [0.1, 0.1, 0.4, 0.4], 0.6),    # assigned to Fido: answered
        item("two-pets", [0.5, 0.5, 0.9, 0.9], 0.5),    # second animal on the photo: still open
        item("whole", None, 0.55),                      # whole-photo result, whole-photo ref: answered
        item("whole", [0.1, 0.1, 0.5, 0.5], 0.5),       # an animal crop on that photo: still open
        item("legacy", None, 0.5),                      # legacy whole-photo ref: answered
        item("skipped", [0.1, 0.1, 0.5, 0.5], 0.5),
        item("neg", [0.2, 0.2, 0.6, 0.6], 0.5),
    ])
    monkeypatch.setattr(state, "manual_scan_result", {"status": "idle", "ran_at": "x", "counts": {}})

    listed = asyncio.run(api.get_scan_low_confidence())["assets"]
    assert [(a["id"], a["bbox"]) for a in listed] == [
        ("two-pets", [0.5, 0.5, 0.9, 0.9]), ("whole", [0.1, 0.1, 0.5, 0.5])]
    assert asyncio.run(api.get_scan_result())["counts"]["low_confidence"] == len(listed)


def test_manual_scan_progress_flows_from_on_counts_to_scan_result(tmp_path, monkeypatch):
    """Counts relayed mid-scan show up as total/processed, and a later snapshot never
    leaves the result without a total (no clear-then-update gap)."""
    import inference
    import state
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    seen = []

    def fake_run_scan(data_dir, *, on_counts, **kw):
        on_counts({"added": 0, "fetched": 10, "processed": 3})
        seen.append(asyncio.run(api.get_scan_result()))
        on_counts({"added": 1, "fetched": 10, "processed": 7})
        seen.append(asyncio.run(api.get_scan_result()))
        return {}, []

    monkeypatch.setattr(inference, "run_scan", fake_run_scan)

    async def go():
        monkeypatch.setattr(state, "scan_lock", asyncio.Lock())
        state.scan_generation += 1
        await api._run_manual_scan(state.scan_generation, "2026-01-01")

    asyncio.run(go())
    assert [(r["total"], r["processed"]) for r in seen] == [(10, 3), (10, 7)]
    assert all("processed" not in r["counts"] for r in seen)


def test_list_pets_sorted_by_name_case_insensitive(monkeypatch):
    import data
    config = {"mautz": {}, "Dobby": {}, "chewbacca": {}, "Bella": {}}
    monkeypatch.setattr(data, "load_config", lambda dd: config)
    monkeypatch.setattr(data, "load_pet_refs", lambda pid, dd: [])
    r = asyncio.run(api.list_pets())
    assert [p["name"] for p in r["pets"]] == ["Bella", "chewbacca", "Dobby", "mautz"]


def test_borderline_skips_photo_where_pet_is_already_confident(monkeypatch):
    """A photo whose best crop already passes the threshold drops its other crops (see #63)."""
    import contextlib
    import json as _json

    import data
    import embedder as emb
    import poller

    class _Clf:
        def predict_proba(self, v):
            p = float(v[0][0])
            return [[p, 1 - p]]

    class _Scaler:
        def transform(self, v):
            return v

    crops = {
        "both": [({"crop_idx": 0, "bbox": [0.4, 0.1, 0.7, 0.9]}, [0.95]),
                 ({"crop_idx": 1, "bbox": [0.9, 0.3, 1.0, 0.6]}, [0.6])],
        "unsure": [({"crop_idx": 0, "bbox": [0.1, 0.1, 0.5, 0.9]}, [0.6])],
    }
    monkeypatch.setattr(poller, "THRESHOLD", 0.8)
    monkeypatch.setattr(data, "load_config", lambda dd: {"Rex": {"person_id": "p1"}})
    monkeypatch.setattr(data, "load_pet_asset_ids", lambda pid, dd: ["ref"])
    monkeypatch.setattr(data, "load_negatives", lambda dd: [])
    monkeypatch.setattr(data, "load_skipped_ids", lambda dd: [])

    async def fake_search(client, ref_ids, cfg, exclude):
        return [{"id": aid} for aid in crops]

    monkeypatch.setattr(api, "_visual_search", fake_search)
    monkeypatch.setattr(api, "_slim_asset", lambda a: {"id": a["id"]})
    monkeypatch.setattr(api, "_build_classifier_from_config", lambda cfg: (["Rex", "unknown"], _Clf(), _Scaler()))
    monkeypatch.setattr(api, "inference_session", contextlib.nullcontext)
    monkeypatch.setattr(emb, "get_crops_and_embed", lambda aid: crops[aid])

    async def run():
        resp = await api.get_borderline("Rex")
        body = b"".join([chunk async for chunk in resp.body_iterator])
        return _json.loads(body)

    r = asyncio.run(run())
    assert [(a["id"], a["crops"][0]["crop_idx"]) for a in r["assets"]] == [("unsure", 0)]
