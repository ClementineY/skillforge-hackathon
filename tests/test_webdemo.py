import pytest

flask = pytest.importorskip("flask")

from skillforge.webdemo import create_app


def test_webdemo_index_and_job_api(tmp_path):
    app = create_app(tmp_path)
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"SkillForge Control Room" in response.data
    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    assert "text" in jobs.get_json()
