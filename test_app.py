from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_billing_ticket():
    response = client.post("/predict", json={"text": "I was charged twice"})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "Billing"
    assert body["priority"] == "High"
    assert 0.0 <= body["confidence"] <= 1.0

def test_predict_empty_text_returns_422():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422

def test_predict_whitespace_returns_422():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422

def test_predict_batch_endpoint():
    response = client.post("/predict-batch", json={
        "texts": ["I was charged twice", "Production API is returning 500 error"]
    })
    assert response.status_code == 200
    assert len(response.json()) == 2
