from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=100, ge=1, le=512)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=1000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.2, ge=0.5, le=2.0)
    session_id: Optional[str] = Field(default=None, max_length=128)
    use_search: bool = False


class Source(BaseModel):
    title: str
    url: str
    provider: str = ""


class ChatResponse(BaseModel):
    response: str
    latency_ms: float
    tokens_generated: int
    checkpoint: str
    stage: str
    intent: str = "chat"
    sources: List[Source] = Field(default_factory=list)
    search_provider: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    checkpoint: str
    stage: str
    humor_loaded: bool = False
    joke_mode: str = "generate"
    search_enabled: bool = False
    search_providers: List[str] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    name: str
    stage: str
    parameters: int
    device: str
    checkpoint: str
    tokenizer: str
    architecture: Dict[str, Any]
    generation_defaults: Dict[str, Any]
    humor: Optional[Dict[str, Any]] = None
    search: Optional[Dict[str, Any]] = None
    training: Dict[str, Any]
    limitations: List[str]


class TrainingStatusResponse(BaseModel):
    pretrain: Optional[Dict[str, Any]] = None
    sft: Optional[Dict[str, Any]] = None


class TripPlanRequest(BaseModel):
    origin: Optional[str] = Field(default=None, max_length=160)
    destination: Optional[str] = Field(default=None, max_length=160)
    query: Optional[str] = Field(default=None, max_length=600)
    preference: Optional[str] = Field(
        default=None, pattern="^(fastest|cheapest|least_transfers|comfortable)$"
    )
    limit: int = Field(default=4, ge=1, le=6)
    avoid_modes: Optional[List[str]] = None
    require_modes: Optional[List[str]] = None
    via: Optional[List[str]] = None
    traveler_profile: Optional[str] = Field(
        default=None, pattern="^(regular|family|senior|budget)$"
    )


class TripPlace(BaseModel):
    id: str
    name: str
    kind: str
    state: str


class PlaceSuggestion(BaseModel):
    id: str
    name: str
    kind: str
    state: str
    district: str
    label: str = ""
    match: Optional[str] = None
    distanceKm: Optional[float] = None


class PlaceSuggestionsResponse(BaseModel):
    suggestions: List[PlaceSuggestion]
    total: int


class NearbyPlacesResponse(BaseModel):
    places: List[PlaceSuggestion]


class GlobalPlaceSuggestion(PlaceSuggestion):
    lat: float
    lon: float
    nearestPlace: str
    nearestPlaceId: str
    source: str = "OpenStreetMap"


class GlobalPlaceSuggestionsResponse(BaseModel):
    suggestions: List[GlobalPlaceSuggestion]
    attribution: str


class TripLeg(BaseModel):
    edgeId: str = ""
    from_: str = Field(..., alias="from")
    to: str
    mode: str
    service: str
    distanceKm: float
    durationMin: int
    waitMin: int
    fareInr: int
    frequency: str
    comfort: int
    reliability: int
    source: str
    dataConfidence: str
    verified: bool = False
    note: str = ""
    sourceCheck: Optional[Dict[str, Any]] = None
    overlayApplied: bool = False
    overlaySourceId: Optional[str] = None


class RouteAlternative(BaseModel):
    id: str
    title: str
    summary: str
    legs: List[TripLeg]
    totalDurationMin: int
    totalFareInr: int
    transfers: int
    modes: List[str]
    score: float
    confidence: str
    dataConfidence: str
    provenance: List[str]
    learnedDelta: float = 0.0
    averageComfort: float
    averageReliability: float
    highlights: List[str]
    warnings: List[str]
    rankReasons: List[str] = Field(default_factory=list)
    sourceFreshness: Dict[str, Any] = Field(default_factory=dict)
    overlayApplied: bool = False
    overlayAdjustments: int = 0
    overlaySources: List[str] = Field(default_factory=list)


class TripIntentInfo(BaseModel):
    query: str = ""
    origin: Optional[str] = None
    destination: Optional[str] = None
    via: List[str] = Field(default_factory=list)
    preference: Optional[str] = None
    avoid_modes: List[str] = Field(default_factory=list)
    require_modes: List[str] = Field(default_factory=list)
    traveler_profile: str = "regular"
    summary: str = ""


class TripFilters(BaseModel):
    avoidModes: List[str] = Field(default_factory=list)
    requireModes: List[str] = Field(default_factory=list)
    via: List[str] = Field(default_factory=list)
    travelerProfile: str = "regular"


class RouteFeedbackRequest(BaseModel):
    query: Optional[str] = Field(default=None, max_length=600)
    origin: Optional[str] = Field(default=None, max_length=160)
    destination: Optional[str] = Field(default=None, max_length=160)
    preference: Optional[str] = None
    traveler_profile: Optional[str] = None
    avoid_modes: List[str] = Field(default_factory=list)
    require_modes: List[str] = Field(default_factory=list)
    via: List[str] = Field(default_factory=list)
    limit: int = Field(default=4, ge=1, le=6)
    selected_route_id: str = Field(..., min_length=1, max_length=120)
    rating: int = Field(default=5, ge=1, le=5)
    outcome: str = Field(default="completed", pattern="^(completed|failed|unknown)$")
    rejected_route_ids: List[str] = Field(default_factory=list)
    comment: Optional[str] = Field(default=None, max_length=600)


class RouteFeedbackResponse(BaseModel):
    status: str
    recordId: str
    totalRecords: int
    message: str


class RouteFeedbackStatsResponse(BaseModel):
    total: int
    byOutcome: Dict[str, int]
    byRating: Dict[str, int]
    lastTimestamp: Optional[float] = None


class GraphSource(BaseModel):
    id: str
    name: str
    url: Optional[str] = None
    license: str
    kind: str
    redistributable: bool


class GraphMeta(BaseModel):
    generatedAt: Optional[str] = None
    inputDigest: Optional[str] = None
    counts: Dict[str, Any] = Field(default_factory=dict)
    sources: List[GraphSource] = Field(default_factory=list)


class TripPlanResponse(BaseModel):
    origin: TripPlace
    destination: TripPlace
    preference: str
    intent: TripIntentInfo
    filters: TripFilters
    alternatives: List[RouteAlternative]
    bestFor: Dict[str, str]
    graphMeta: GraphMeta
    sourceChecks: Dict[str, Any] = Field(default_factory=dict)
    overlays: Dict[str, Any] = Field(default_factory=dict)
    ranker: Dict[str, Any] = Field(default_factory=dict)
    disclaimer: str
