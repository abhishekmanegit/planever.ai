import re

from fastapi.testclient import TestClient

from backend.app import create_app


class FakeService:
    def health(self):
        return {
            "status": "ok",
            "model_loaded": True,
            "device": "cpu",
            "checkpoint": "/tmp/fake.pt",
            "stage": "sft",
        }

    def info(self):
        return {
            "name": "AbhiAI",
            "stage": "sft",
            "parameters": 1234,
            "device": "cpu",
            "checkpoint": "/tmp/fake.pt",
            "tokenizer": "/tmp/tokenizer.json",
            "architecture": {"block_size": 64},
            "generation_defaults": {"max_new_tokens": 150},
            "training": {"pretrain": None, "sft": None},
            "limitations": ["fake model"],
        }

    def training_status(self):
        return {"pretrain": {"status": "completed"}, "sft": {"status": "completed"}}

    def chat(self, message, **kwargs):
        return {
            "response": f"echo: {message}",
            "latency_ms": 1.5,
            "tokens_generated": 2,
            "checkpoint": "/tmp/fake.pt",
            "stage": "sft",
        }


def make_client() -> TestClient:
    return TestClient(create_app(service=FakeService()))


def test_health_endpoint() -> None:
    with make_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["stage"] == "sft"


def test_plan_trip_endpoint() -> None:
    with make_client() as client:
        response = client.post(
            "/plan_trip",
            json={"origin": "Hatkangale", "destination": "Tirupati", "preference": "fastest"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["origin"]["name"] == "Hatkanagale"
    assert len(data["alternatives"]) >= 3
    assert data["alternatives"][0]["legs"][0]["from"] == "Hatkanagale"


def test_plan_trip_endpoint_accepts_smart_query() -> None:
    with make_client() as client:
        response = client.post(
            "/plan_trip",
            json={"query": "cheapest route from Hatkangale to Tirupati avoiding buses"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["intent"]["preference"] == "cheapest"
    assert data["filters"]["avoidModes"] == ["bus"]
    assert all("bus" not in route["modes"] for route in data["alternatives"])


def test_plan_trip_endpoint_requires_places_or_query() -> None:
    with make_client() as client:
        response = client.post("/plan_trip", json={"origin": "Hatkangale"})
    assert response.status_code == 400


def test_frontend_index_is_not_cached() -> None:
    with make_client() as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "no-cache" in response.headers["cache-control"]


def test_hashed_assets_are_immutably_cached() -> None:
    with make_client() as client:
        index = client.get("/")
        match = re.search(r'(?:href|src)="(/assets/[^"]+)"', index.text)
        assert match is not None
        response = client.get(match.group(1))
    assert response.status_code == 200
    assert "immutable" in response.headers["cache-control"]


def test_model_info_endpoint() -> None:
    with make_client() as client:
        response = client.get("/model/info")
    assert response.status_code == 200
    assert response.json()["name"] == "AbhiAI"
    assert response.json()["parameters"] == 1234


def test_training_status_endpoint() -> None:
    with make_client() as client:
        response = client.get("/training/status")
    assert response.status_code == 200
    assert response.json()["pretrain"]["status"] == "completed"


def test_chat_endpoint() -> None:
    with make_client() as client:
        response = client.post("/chat", json={"message": "What is a stack?"})
    assert response.status_code == 200
    assert response.json()["response"] == "echo: What is a stack?"
    assert response.json()["tokens_generated"] == 2


def test_chat_rejects_empty_message() -> None:
    with make_client() as client:
        response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_rejects_invalid_generation_parameters() -> None:
    with make_client() as client:
        response = client.post(
            "/chat",
            json={"message": "hello", "max_new_tokens": 0, "top_p": 0.0},
        )
    assert response.status_code == 422


def test_chat_accepts_search_flag() -> None:
    with make_client() as client:
        response = client.post(
            "/chat",
            json={"message": "who is the prime minister of india?", "use_search": True},
        )
    assert response.status_code == 200
    assert response.json()["response"].startswith("echo:")


def test_route_feedback_endpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_FEEDBACK", str(tmp_path / "routes.jsonl"))
    with make_client() as client:
        plan_response = client.post(
            "/plan_trip",
            json={"origin": "Hatkangale", "destination": "Tirupati", "preference": "fastest"},
        )
        selected_id = plan_response.json()["alternatives"][0]["id"]
        response = client.post(
            "/route_feedback",
            json={
                "origin": "Hatkangale",
                "destination": "Tirupati",
                "preference": "fastest",
                "selected_route_id": selected_id,
                "rating": 5,
                "outcome": "completed",
            },
        )
        stats_response = client.get("/route_feedback/stats")

    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert response.json()["totalRecords"] == 1
    assert stats_response.status_code == 200
    assert stats_response.json()["total"] == 1


def test_route_feedback_replays_active_filters(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_FEEDBACK", str(tmp_path / "routes.jsonl"))
    with make_client() as client:
        plan = client.post(
            "/plan_trip",
            json={"query": "fastest from Hatkangale to Tirupati avoiding buses"},
        ).json()
        selected_id = plan["alternatives"][0]["id"]
        response = client.post(
            "/route_feedback",
            json={
                "query": "fastest from Hatkangale to Tirupati avoiding buses",
                "preference": "fastest",
                "avoid_modes": ["bus"],
                "limit": len(plan["alternatives"]),
                "selected_route_id": selected_id,
                "rating": 5,
            },
        )
    assert response.status_code == 200
    assert response.json()["status"] == "saved"


def test_route_feedback_rejects_unknown_selected_route(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_FEEDBACK", str(tmp_path / "routes.jsonl"))
    with make_client() as client:
        response = client.post(
            "/route_feedback",
            json={
                "origin": "Hatkangale",
                "destination": "Tirupati",
                "selected_route_id": "route-does-not-exist",
            },
        )
    assert response.status_code == 400


def test_route_sources_status_endpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_SOURCES_STATUS", str(tmp_path / "status.json"))
    with make_client() as client:
        response = client.get("/route_sources/status")
    assert response.status_code == 200
    assert response.json()["overall"] == "unknown"
    assert len(response.json()["sources"]) == 4


def test_route_overlays_status_endpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ABHIAI_ROUTE_OVERLAY_DIR", str(tmp_path / "overlays"))
    with make_client() as client:
        response = client.get("/route_overlays/status")
    assert response.status_code == 200
    assert response.json()["overall"] == "none"
    assert response.json()["files"] == []


def test_place_suggestions_endpoint() -> None:
    with make_client() as client:
        response = client.get("/place_suggestions", params={"q": "tiru", "limit": 3})
    assert response.status_code == 200
    data = response.json()
    names = [place["name"] for place in data["suggestions"]]
    assert data["total"] == len(data["suggestions"]) == 3
    assert "Tirupati" in names
    assert all(place["id"] and place["label"] for place in data["suggestions"])


def test_place_suggestions_endpoint_defaults_to_popular_places() -> None:
    with make_client() as client:
        response = client.get("/place_suggestions")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == len(data["suggestions"]) == 8
    assert all(place.get("match") is None for place in data["suggestions"])


def test_nearby_places_endpoint() -> None:
    with make_client() as client:
        response = client.get(
            "/nearby_places", params={"lat": 13.63, "lon": 79.42, "limit": 2}
        )
    assert response.status_code == 200
    places = response.json()["places"]
    assert len(places) == 2
    assert places[0]["name"] == "Tirupati"
    assert places[0]["distanceKm"] < 20
    assert places[0]["distanceKm"] <= places[1]["distanceKm"]


def test_geocode_suggestions_endpoint(monkeypatch) -> None:
    from backend import photon_geocoder

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "features": [
                    {
                        "properties": {
                            "osm_type": "N",
                            "osm_id": 123,
                            "osm_value": "village",
                            "type": "city",
                            "name": "Test Village",
                            "county": "Test Mandal",
                            "state": "Andhra Pradesh",
                            "countrycode": "IN",
                        },
                        "geometry": {"coordinates": [79.42, 13.63]},
                    }
                ]
            }

    photon_geocoder._fetch_features.cache_clear()
    monkeypatch.setattr(photon_geocoder.httpx, "get", lambda *args, **kwargs: FakeResponse())
    try:
        with make_client() as client:
            response = client.get("/geocode_suggestions", params={"q": "test village"})
    finally:
        photon_geocoder._fetch_features.cache_clear()

    assert response.status_code == 200
    data = response.json()
    assert data["attribution"].startswith("Location search data")
    assert len(data["suggestions"]) == 1
    place = data["suggestions"][0]
    assert place["name"] == "Test Village"
    assert place["nearestPlace"] == "Tirupati"
    assert place["source"] == "OpenStreetMap"


def test_plan_trip_endpoint_geocodes_unknown_smart_query_places(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.trip_planner.search_global_places",
        lambda value, limit=1: [
            {"nearestPlaceId": "hatkanagale", "nearestPlace": "Hatkanagale"}
        ],
    )
    with make_client() as client:
        response = client.post("/plan_trip", json={"query": "Wagholi to Tirupati"})
    assert response.status_code == 200
    data = response.json()
    assert data["origin"]["name"] == "Hatkanagale"
    assert "wagholi mapped to nearest supported stop Hatkanagale" in data["intent"]["summary"]
