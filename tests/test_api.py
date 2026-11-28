from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_valid():
    payload = {
        "highway_distance_km": 4.5,
        "nearby_pumps": 3,
        "price_rs": 100.5,
        "trucks_passing": 1200,
        "temp_c": 29.0,
        "staff": 10,
        "ownership": "private",
        "zone": "Highway",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "predicted_litres_per_day" in data
    assert data["predicted_litres_per_day"] > 0


def test_predict_missing_field_returns_422():
    res = client.post("/predict", json={"price_rs": 100.5})
    assert res.status_code == 422