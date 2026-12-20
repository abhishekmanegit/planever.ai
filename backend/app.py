from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from backend.ranker import route_features
from backend.route_feedback import RouteFeedbackStore
from backend.route_overlays import RouteOverlayStore
from backend.route_sources import RouteSourceStatusStore
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    GlobalPlaceSuggestionsResponse,
    HealthResponse,
    ModelInfoResponse,
    NearbyPlacesResponse,
    PlaceSuggestionsResponse,
    RouteFeedbackRequest,
    RouteFeedbackResponse,
    RouteFeedbackStatsResponse,
    TrainingStatusResponse,
    TripPlanRequest,
    TripPlanResponse,
)
from backend.photon_geocoder import search_places as search_global_places
from backend.place_search import nearest_places, suggest_places
from backend.service import ModelService
from backend.trip_planner import plan_trip


@asynccontextmanager
async def lifespan(app: FastAPI):
    if app.state.service is None:
        try:
            app.state.service = ModelService()
            app.state.startup_error = None
        except Exception as exc:
            app.state.service = None
            app.state.startup_error = str(exc)
    yield


def get_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        detail = getattr(
            request.app.state,
            "startup_error",
            "Model is not loaded. Run pretraining/SFT first.",
        )
        raise HTTPException(status_code=503, detail=detail)
    return service


def create_app(service: Optional[ModelService] = None) -> FastAPI:
    app = FastAPI(
        title="AbhiAI",
        description="Local educational chatbot and India trip route planner.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.startup_error = None

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def static_cache_policy(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/":
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        elif request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    @app.get("/health", response_model=HealthResponse)
    def health(service: ModelService = Depends(get_service)):
        return service.health()

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info(service: ModelService = Depends(get_service)):
        return service.info()

    @app.get("/training/status", response_model=TrainingStatusResponse)
    def training_status(service: ModelService = Depends(get_service)):
        return service.training_status()

    @app.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, service: ModelService = Depends(get_service)):
        try:
            return service.chat(
                message=payload.message,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_k=payload.top_k,
                top_p=payload.top_p,
                repetition_penalty=payload.repetition_penalty,
                session_id=payload.session_id,
                use_search=payload.use_search,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/plan_trip", response_model=TripPlanResponse)
    def trip_plan(payload: TripPlanRequest):
        if not payload.query and not (payload.origin and payload.destination):
            raise HTTPException(
                status_code=400,
                detail="Provide a query, or both origin and destination.",
            )
        try:
            return plan_trip(
                origin_query=payload.origin,
                destination_query=payload.destination,
                preference=payload.preference,
                limit=payload.limit,
                query=payload.query,
                avoid_modes=payload.avoid_modes,
                 require_modes=payload.require_modes,
                 via=payload.via,
                 traveler_profile=payload.traveler_profile,
                 geocode_fallback=True,
             )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/place_suggestions", response_model=PlaceSuggestionsResponse)
    def place_suggestions(
        q: str = Query(default="", max_length=120),
        limit: int = Query(default=8, ge=1, le=10),
    ):
        suggestions = suggest_places(q, limit=limit)
        return {"suggestions": suggestions, "total": len(suggestions)}

    @app.get("/geocode_suggestions", response_model=GlobalPlaceSuggestionsResponse)
    def geocode_suggestions(
        q: str = Query(default="", max_length=120),
        limit: int = Query(default=6, ge=1, le=10),
    ):
        suggestions = search_global_places(q, limit=limit)
        return {
            "suggestions": suggestions,
            "attribution": "Location search data © OpenStreetMap contributors, via Photon",
        }

    @app.get("/nearby_places", response_model=NearbyPlacesResponse)
    def nearby_places(
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
        limit: int = Query(default=1, ge=1, le=5),
    ):
        return {"places": nearest_places(lat, lon, limit=limit)}

    @app.post("/route_feedback", response_model=RouteFeedbackResponse)
    def route_feedback(payload: RouteFeedbackRequest):
        if not payload.query and not (payload.origin and payload.destination):
            raise HTTPException(
                status_code=400,
                detail="Provide a query, or both origin and destination.",
            )
        try:
            plan = plan_trip(
                origin_query=payload.origin,
                destination_query=payload.destination,
                preference=payload.preference,
                limit=payload.limit,
                query=payload.query,
                avoid_modes=payload.avoid_modes,
                 require_modes=payload.require_modes,
                 via=payload.via,
                 traveler_profile=payload.traveler_profile,
                 geocode_fallback=True,
             )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        alternatives = plan["alternatives"]
        selected = next(
            (route for route in alternatives if route["id"] == payload.selected_route_id),
            None,
        )
        if selected is None:
            raise HTTPException(status_code=400, detail="Selected route is not in this plan.")

        profile = plan["filters"]["travelerProfile"]
        rejected_ids = set(payload.rejected_route_ids) or {
            route["id"] for route in alternatives if route["id"] != selected["id"]
        }
        features_by_id = {
            route["id"]: route_features(route, plan, profile) for route in alternatives
        }
        store = RouteFeedbackStore()
        record = {
            "query": payload.query,
            "origin": plan["origin"]["name"],
            "destination": plan["destination"]["name"],
            "originId": plan["origin"]["id"],
            "destinationId": plan["destination"]["id"],
            "preference": plan["preference"],
            "travelerProfile": profile,
            "selectedRouteId": selected["id"],
            "selectedSummary": selected["summary"],
            "rating": payload.rating,
            "outcome": payload.outcome,
            "comment": payload.comment,
            "alternatives": [
                {
                    "id": route["id"],
                    "rank": index + 1,
                    "summary": route["summary"],
                    "features": features_by_id[route["id"]],
                    "selected": route["id"] == selected["id"],
                    "rejected": route["id"] in rejected_ids,
                }
                for index, route in enumerate(alternatives)
            ],
        }
        stored = store.log(record)
        return {
            "status": "saved",
            "recordId": stored["id"],
            "totalRecords": store.stats()["total"],
            "message": "Route feedback saved for local ranker training.",
        }

    @app.get("/route_feedback/stats", response_model=RouteFeedbackStatsResponse)
    def route_feedback_stats():
        return RouteFeedbackStore().stats()

    @app.get("/route_sources/status", response_model=Dict[str, Any])
    def route_sources_status():
        return RouteSourceStatusStore().summary()

    @app.get("/route_overlays/status", response_model=Dict[str, Any])
    def route_overlays_status():
        return RouteOverlayStore().status()

    dist_dir = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if dist_dir.exists():
        app.mount("/", StaticFiles(directory=dist_dir, html=True), name="frontend")
    else:

        @app.get("/")
        def root():
            return {
                "name": "AbhiAI",
                "status": "backend running",
                "docs": "/docs",
                "frontend": "Run `npm run build` in frontend/ to serve the UI here.",
                "endpoints": [
                    "/health",
                    "/model/info",
                    "/training/status",
                    "/chat",
                    "/plan_trip",
                    "/route_feedback",
                    "/route_feedback/stats",
                    "/route_sources/status",
                    "/route_overlays/status",
                ],
            }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("ABHIAI_HOST", "127.0.0.1")
    uvicorn.run("backend.app:app", host=host, port=8000, reload=False)
