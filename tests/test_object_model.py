"""GET /api/objects/{id}/model.glb serves the uploaded GLB for dropdown thumbnails."""
from fastapi.testclient import TestClient

from llm_policy_maker.app import app

client = TestClient(app)


def test_model_glb_rejects_bad_and_unknown_ids():
    assert client.get("/api/objects/not-an-id/model.glb").status_code == 400
    assert client.get("/api/objects/" + "0" * 64 + "/model.glb").status_code == 404


def test_model_glb_serves_every_listed_object():
    for meta in client.get("/api/objects").json():
        r = client.get(f"/api/objects/{meta['id']}/model.glb")
        assert r.status_code == 200
        assert r.content[:4] == b"glTF"
