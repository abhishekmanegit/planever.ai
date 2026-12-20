import { useEffect, useState } from "react";
import { planTrip, sendRouteFeedback } from "../api";
import { copyText } from "../clipboard";
import {
  AlertIcon,
  ArrowsLeftRightIcon,
  AutoIcon,
  BusIcon,
  CabIcon,
  CheckIcon,
  ClockIcon,
  CopyIcon,
  CpuIcon,
  IndianRupeeIcon,
  LockIcon,
  ShieldCheckIcon,
  TrainIcon,
  WalkIcon,
} from "./Icons";
import PlaceAutocomplete from "./PlaceAutocomplete";

const PREFERENCES = [
  { id: "fastest", label: "Fastest" },
  { id: "cheapest", label: "Cheapest" },
  { id: "least_transfers", label: "Fewest changes" },
  { id: "comfortable", label: "Comfortable" },
];

const SAMPLES = [
  { origin: "Hatkangale", destination: "Tirupati", label: "Hatkangale → Tirupati" },
  { origin: "Hatkangale", destination: "Tirumala Temple", label: "Hatkangale → Tirumala" },
  { origin: "Renigunta", destination: "Tirumala Temple", label: "Renigunta → Tirumala" },
  { origin: "Pune", destination: "Tirupati", label: "Pune → Tirupati" },
  {
    query: "cheapest family route from Hatkangale to Tirupati avoiding buses",
    label: "Smart query: family + no bus",
  },
];

const PROFILES = [
  { id: "regular", label: "Regular" },
  { id: "family", label: "Family" },
  { id: "senior", label: "Senior" },
  { id: "budget", label: "Budget" },
];

const AVOID_MODES = [
  { id: "bus", label: "Avoid bus" },
  { id: "auto", label: "Avoid auto" },
  { id: "cab", label: "Avoid cab" },
  { id: "train", label: "Avoid train" },
];

const MODE_LABELS = {
  train: "Train",
  bus: "Bus",
  auto: "Auto",
  cab: "Cab",
  walk: "Walk",
};

const MODE_ICONS = {
  train: TrainIcon,
  bus: BusIcon,
  auto: AutoIcon,
  cab: CabIcon,
  walk: WalkIcon,
};

function ModeSymbol({ mode }) {
  const Icon = MODE_ICONS[mode] || WalkIcon;
  return <Icon />;
}

function HeritageRouteScene() {
  return (
    <div className="heritage-scene">
      <svg viewBox="0 0 420 230" role="presentation" focusable="false">
        <defs>
          <linearGradient id="gopuramGold" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--gold)" />
            <stop offset="100%" stopColor="var(--accent-2)" />
          </linearGradient>
          <linearGradient id="gopuramRose" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" />
            <stop offset="100%" stopColor="var(--accent-2)" />
          </linearGradient>
          <radialGradient id="templeAura">
            <stop offset="0%" stopColor="var(--accent-soft)" />
            <stop offset="100%" stopColor="transparent" />
          </radialGradient>
        </defs>

        <ellipse className="heritage-aura" cx="210" cy="112" rx="168" ry="98" fill="url(#templeAura)" />
        <ellipse className="heritage-ground" cx="210" cy="207" rx="154" ry="15" />

        <circle className="heritage-mandala" cx="210" cy="108" r="84" />
        <circle className="heritage-mandala heritage-mandala-inner" cx="210" cy="108" r="58" />

        <g className="heritage-side-tower tower-left">
          <polygon className="temple-stone" points="74,188 134,188 126,148 82,148" />
          <polygon className="temple-face" points="82,148 126,148 120,116 88,116" />
          <polygon className="temple-stone" points="88,116 120,116 114,88 94,88" />
          <path className="temple-arch" d="M97 182v-17a13 13 0 0 1 26 0v17z" />
          <path className="temple-arch" d="M101 142v-12a9 9 0 0 1 18 0v12z" />
          <path className="temple-arch" d="M104 110v-9a6 6 0 0 1 12 0v9z" />
        </g>

        <g className="heritage-side-tower tower-right">
          <polygon className="temple-stone" points="286,188 346,188 338,148 294,148" />
          <polygon className="temple-face" points="294,148 338,148 332,116 300,116" />
          <polygon className="temple-stone" points="300,116 332,116 326,88 306,88" />
          <path className="temple-arch" d="M297 182v-17a13 13 0 0 1 26 0v17z" />
          <path className="temple-arch" d="M301 142v-12a9 9 0 0 1 18 0v12z" />
          <path className="temple-arch" d="M304 110v-9a6 6 0 0 1 12 0v9z" />
        </g>

        <g className="heritage-main-tower">
          <g className="heritage-tier tier-base">
            <polygon className="temple-stone" points="152,186 268,186 258,148 162,148" />
            <path className="temple-arch" d="M174 180v-19a15 15 0 0 1 30 0v19z" />
            <path className="temple-arch" d="M195 180v-19a15 15 0 0 1 30 0v19z" />
            <path className="temple-arch" d="M216 180v-19a15 15 0 0 1 30 0v19z" />
          </g>
          <g className="heritage-tier tier-two">
            <polygon className="temple-face" points="164,148 256,148 247,116 173,116" />
            <path className="temple-arch" d="M186 142v-16a12 12 0 0 1 24 0v16z" />
            <path className="temple-arch" d="M210 142v-16a12 12 0 0 1 24 0v16z" />
          </g>
          <g className="heritage-tier tier-three">
            <polygon className="temple-stone" points="176,116 244,116 236,86 184,86" />
            <path className="temple-arch" d="M196 110v-14a10 10 0 0 1 20 0v14z" />
            <path className="temple-arch" d="M224 110v-14a10 10 0 0 1 20 0v14z" />
          </g>
          <g className="heritage-tier tier-four">
            <polygon className="temple-face" points="188,86 232,86 225,58 195,58" />
            <path className="temple-arch" d="M201 80v-12a9 9 0 0 1 18 0v12z" />
          </g>
          <g className="heritage-tier tier-top">
            <polygon className="temple-stone" points="198,58 222,58 218,36 202,36" />
            <path className="heritage-finial" d="M210 36V17" />
            <circle className="heritage-finial-dot" cx="210" cy="14" r="3" />
          </g>
        </g>

        <path className="heritage-route-line" d="M20 201C78 174 118 210 172 190s92-34 142-8 72 18 88 12" />
        <circle className="heritage-traveller" cx="20" cy="201" r="5" />

        <g className="heritage-diya diya-left">
          <ellipse className="diya-bowl" cx="48" cy="205" rx="17" ry="5" />
          <path className="diya-flame" d="M48 199c-6-5-2-11 0-15 2 4 6 10 0 15z" />
        </g>
        <g className="heritage-diya diya-right">
          <ellipse className="diya-bowl" cx="372" cy="205" rx="17" ry="5" />
          <path className="diya-flame" d="M372 199c-6-5-2-11 0-15 2 4 6 10 0 15z" />
        </g>
      </svg>
      <span className="heritage-caption">Meenakshi-inspired · Madurai</span>
    </div>
  );
}

function durationText(minutes) {
  const hours = Math.floor(minutes / 60);
  const mins = minutes % 60;
  if (hours >= 24) {
    const days = Math.floor(hours / 24);
    return `${days}d ${hours % 24}h ${mins}m`;
  }
  return `${hours}h ${mins}m`;
}

function routeText(route) {
  const legs = route.legs.map(
    (leg, index) =>
      `${index + 1}. ${leg.from} → ${leg.to} [${MODE_LABELS[leg.mode] || leg.mode}] ${leg.service}, ${durationText(leg.durationMin)}, ₹${leg.fareInr}`,
  );
  return [
    `${route.title}: ${route.summary}`,
    ...legs,
    `Highlights: ${route.highlights.join(" · ")}`,
    route.warnings.join(" "),
  ].join("\n");
}

export default function TripPlanner() {
  const [origin, setOrigin] = useState("Hatkangale");
  const [destination, setDestination] = useState("Tirupati");
  const [query, setQuery] = useState("");
  const [preference, setPreference] = useState("fastest");
  const [preferenceTouched, setPreferenceTouched] = useState(false);
  const [profile, setProfile] = useState("regular");
  const [profileTouched, setProfileTouched] = useState(false);
  const [avoidModes, setAvoidModes] = useState([]);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [feedbackStatus, setFeedbackStatus] = useState("");
  const [feedbackBusy, setFeedbackBusy] = useState(false);

  useEffect(() => {
    if (!copiedId) return undefined;
    const timer = window.setTimeout(() => setCopiedId(null), 1600);
    return () => window.clearTimeout(timer);
  }, [copiedId]);

  async function handleSubmit(event) {
    event.preventDefault();
    const smartQuery = query.trim();
    if (loading || (!smartQuery && (!origin.trim() || !destination.trim()))) return;

    const payload = smartQuery
      ? { query: smartQuery }
      : { origin: origin.trim(), destination: destination.trim() };
    if (preferenceTouched) payload.preference = preference;
    if (profileTouched) payload.traveler_profile = profile;
    if (avoidModes.length) payload.avoid_modes = avoidModes;

    setLoading(true);
    setError("");
    setFeedbackStatus("");
    try {
      const result = await planTrip(payload);
      setData(result);
      setPreference(result.preference);
      setProfile(result.filters?.travelerProfile || "regular");
      const bestKey = result.preference === "least_transfers" ? "leastTransfers" : result.preference;
      setSelectedId(result.bestFor[bestKey] || result.alternatives[0]?.id);
    } catch (err) {
      setError(err.message || "Could not plan this route.");
    } finally {
      setLoading(false);
    }
  }

  function updateLocation(field, value) {
    if (field === "origin") setOrigin(value);
    else setDestination(value);
    setQuery("");
    setError("");
    setFeedbackStatus("");
  }

  function applySample(sample) {
    setQuery(sample.query || "");
    setOrigin(sample.origin || "");
    setDestination(sample.destination || "");
    setPreference(sample.preference || "fastest");
    setPreferenceTouched(Boolean(sample.preference));
    setProfile(sample.profile || "regular");
    setProfileTouched(Boolean(sample.profile));
    setAvoidModes(sample.avoidModes || []);
    setData(null);
    setError("");
    setFeedbackStatus("");
  }

  function toggleAvoidMode(mode) {
    setAvoidModes((current) =>
      current.includes(mode) ? current.filter((item) => item !== mode) : [...current, mode],
    );
  }

  async function copyRoute(route) {
    if (await copyText(routeText(route))) {
      setCopiedId(route.id);
      return;
    }
    setError("Clipboard access was blocked.");
  }

  const selectedRoute = data?.alternatives.find((route) => route.id === selectedId);
  const bestKey = data?.preference === "least_transfers" ? "leastTransfers" : data?.preference;
  const bestId = data?.bestFor?.[bestKey] || data?.alternatives?.[0]?.id;
  const canPlan = Boolean(query.trim() || (origin.trim() && destination.trim()));

  async function sendFeedback(outcome) {
    if (!data || !selectedRoute || feedbackBusy) return;
    setFeedbackBusy(true);
    setFeedbackStatus("");
    try {
      const worked = outcome === "worked";
      await sendRouteFeedback({
        query: data.intent?.query || undefined,
        origin: data.origin.name,
        destination: data.destination.name,
        preference: data.preference,
        traveler_profile: data.filters?.travelerProfile,
        avoid_modes: data.filters?.avoidModes || [],
        require_modes: data.filters?.requireModes || [],
        via: data.filters?.via || data.intent?.via || [],
        limit: data.alternatives.length,
        selected_route_id: selectedRoute.id,
        rating: worked ? 5 : 2,
        outcome: worked ? "completed" : "failed",
        rejected_route_ids: data.alternatives
          .filter((route) => route.id !== selectedRoute.id)
          .map((route) => route.id),
      });
      setFeedbackStatus(
        worked
          ? "Saved — this route worked well."
          : "Saved — this route was marked as not ideal.",
      );
    } catch (err) {
      setFeedbackStatus(err.message || "Could not save feedback.");
    } finally {
      setFeedbackBusy(false);
    }
  }

  return (
    <div className="planner-page">
      <section className="planner-hero">
        <div className="planner-hero-copy">
          <span className="planner-eyebrow">India route planner</span>
          <h2>From temple streets to the last mile, planned clearly.</h2>
          <p>
            Describe the journey in plain language or enter places directly. Get ranked
            alternatives with trains, buses, autos, last-mile options, and honest data confidence.
          </p>
          <div className="planner-hero-badges">
            <span>
              <CpuIcon />
              Local model
            </span>
            <span>
              <LockIcon />
              No API keys
            </span>
            <span>
              <ShieldCheckIcon />
              Provenance built in
            </span>
          </div>
        </div>
        <HeritageRouteScene />
      </section>

      <form className="planner-form" onSubmit={handleSubmit} aria-busy={loading}>
        <div className="planner-form-head">
          <div>
            <span className="section-kicker">Journey builder</span>
            <h3>Plan a route</h3>
          </div>
          <p>Search a stop from the supported network, or describe your trip naturally.</p>
        </div>

        <label className="planner-field planner-query-field">
          <span>Smart query (optional)</span>
          <textarea
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setPreferenceTouched(false);
              setProfileTouched(false);
              setAvoidModes([]);
            }}
            placeholder="e.g. cheapest family route from Hatkangale to Tirupati avoiding buses"
            aria-label="Smart trip query"
            rows={2}
          />
        </label>

        <div className="planner-inputs">
          <PlaceAutocomplete
            id="trip-origin"
            label="From"
            value={origin}
            onChange={(value) => updateLocation("origin", value)}
            placeholder="Search village, town, or station"
            ariaLabel="Origin"
            enableCurrentLocation
          />
          <PlaceAutocomplete
            id="trip-destination"
            label="To"
            value={destination}
            onChange={(value) => updateLocation("destination", value)}
            placeholder="Search station, city, or landmark"
            ariaLabel="Destination"
            enableCurrentLocation
          />
        </div>

        <small className="planner-attribution">
          Village and city search uses OpenStreetMap data; routing starts or ends at the nearest
          supported stop.
        </small>

        <div className="planner-controls">
          <div className="planner-filter-stack">
            <div className="preference-row" role="group" aria-label="Route preference">
              {PREFERENCES.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`preference-chip ${preference === item.id ? "active" : ""}`}
                  aria-pressed={preference === item.id}
                  onClick={() => {
                    setPreference(item.id);
                    setPreferenceTouched(true);
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="filter-row">
              <div className="filter-group">
                <span>Traveler</span>
                <div className="preference-row" role="group" aria-label="Traveler profile">
                  {PROFILES.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`preference-chip ${profile === item.id ? "active" : ""}`}
                      aria-pressed={profile === item.id}
                      onClick={() => {
                        setProfile(item.id);
                        setProfileTouched(true);
                      }}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="filter-group">
                <span>Avoid</span>
                <div className="preference-row" role="group" aria-label="Avoid modes">
                  {AVOID_MODES.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`preference-chip ${avoidModes.includes(item.id) ? "active" : ""}`}
                      aria-pressed={avoidModes.includes(item.id)}
                      onClick={() => toggleAvoidMode(item.id)}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="planner-submit">
            <button
              type="submit"
              className="plan-button"
              disabled={loading || !canPlan}
              aria-describedby={!canPlan ? "plan-hint" : undefined}
            >
              {loading ? "Planning..." : "Plan my route"}
            </button>
            {!canPlan && (
              <small className="planner-hint" id="plan-hint">
                Add a start and destination, or describe the trip.
              </small>
            )}
          </div>
        </div>
      </form>

      <div className="planner-samples">
        <span>Try</span>
        {SAMPLES.map((sample) => (
          <button key={sample.label} type="button" onClick={() => applySample(sample)}>
            {sample.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="planner-error" role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="planner-loading" role="status" aria-live="polite">
          <span className="planner-loading-line" />
          <div className="planner-loading-grid" aria-hidden="true">
            {[0, 1, 2].map((item) => (
              <div className="route-skeleton" key={item}>
                <span className="skeleton-line short" />
                <span className="skeleton-line title" />
                <span className="skeleton-line" />
                <div className="skeleton-metrics">
                  <span />
                  <span />
                  <span />
                </div>
              </div>
            ))}
          </div>
          <p>Checking routes, changes, and last-mile options...</p>
        </div>
      )}

      {data && !loading && (
        <>
          <section className="planner-results-head">
            <div>
              <span className="planner-eyebrow">
                {data.origin.name} → {data.destination.name}
              </span>
              <h3>{data.alternatives.length} ways to reach your destination</h3>
              {data.intent?.summary && <p className="planner-intent">{data.intent.summary}</p>}
            </div>
            <p>{data.disclaimer}</p>
          </section>

          <div className="route-grid">
            {data.alternatives.map((route, index) => (
              <article
                key={route.id}
                className={`route-card ${route.id === selectedId ? "selected" : ""}`}
                style={{ animationDelay: `${index * 90}ms` }}
              >
                {route.id === bestId && <span className="route-ribbon">Best match</span>}
                <div
                  className="route-card-main"
                  role="button"
                  tabIndex={0}
                  aria-pressed={route.id === selectedId}
                  aria-labelledby={`route-title-${route.id}`}
                  aria-describedby={`route-summary-${route.id}`}
                  onClick={() => setSelectedId(route.id)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      setSelectedId(route.id);
                    }
                  }}
                >
                  <header className="route-card-head">
                    <div>
                      <span className="route-index">Option {index + 1}</span>
                      <h4 id={`route-title-${route.id}`}>{route.title}</h4>
                    </div>
                    <div className="route-card-flags">
                      {route.id === selectedId && (
                        <span className="route-selected-mark" aria-hidden="true">
                          <CheckIcon />
                        </span>
                      )}
                      <span className={`confidence ${route.confidence}`}>
                        <span className="sr-only">Confidence: </span>
                        {route.confidence}
                      </span>
                    </div>
                  </header>

                  <p className="route-summary" id={`route-summary-${route.id}`}>
                    {route.summary}
                  </p>

                  <div className="route-metrics">
                    <div>
                      <span>
                        <ClockIcon />
                        Time
                      </span>
                      <strong>{durationText(route.totalDurationMin)}</strong>
                    </div>
                    <div>
                      <span>
                        <IndianRupeeIcon />
                        Cost
                      </span>
                      <strong>₹{route.totalFareInr}</strong>
                    </div>
                    <div>
                      <span>
                        <ArrowsLeftRightIcon />
                        Changes
                      </span>
                      <strong>{route.transfers}</strong>
                    </div>
                  </div>

                  <div className="route-mode-track">
                    {route.legs.map((leg, legIndex) => (
                      <span key={`${leg.from}-${leg.to}-${legIndex}`} className={`mode-pill ${leg.mode}`}>
                        <ModeSymbol mode={leg.mode} />
                        {MODE_LABELS[leg.mode] || leg.mode}
                      </span>
                    ))}
                  </div>

                  <div className="route-labels">
                    {route.highlights.slice(0, 3).map((label) => (
                      <span key={label}>{label}</span>
                    ))}
                  </div>
                </div>

                <div className="route-card-footer">
                  <button
                    type="button"
                    className="route-copy"
                    onClick={() => copyRoute(route)}
                  >
                    {copiedId === route.id ? <CheckIcon /> : <CopyIcon />}
                    {copiedId === route.id ? "Copied" : "Copy plan"}
                  </button>
                </div>
              </article>
            ))}
          </div>

          {selectedRoute && (
            <section className="route-detail">
              <div className="route-detail-head">
                <div>
                  <span className="planner-eyebrow">Selected route</span>
                  <h3>{selectedRoute.title}</h3>
                </div>
                <p>{selectedRoute.summary}</p>
              </div>

              <div className="route-detail-summary">
                <div>
                  <span>
                    <ClockIcon />
                    Travel time
                  </span>
                  <strong>{durationText(selectedRoute.totalDurationMin)}</strong>
                </div>
                <div>
                  <span>
                    <IndianRupeeIcon />
                    Estimated fare
                  </span>
                  <strong>₹{selectedRoute.totalFareInr}</strong>
                </div>
                <div>
                  <span>
                    <ArrowsLeftRightIcon />
                    Changes
                  </span>
                  <strong>{selectedRoute.transfers}</strong>
                </div>
                <div>
                  <span>
                    <ShieldCheckIcon />
                    Confidence
                  </span>
                  <strong className={`confidence-text ${selectedRoute.confidence}`}>
                    {selectedRoute.confidence}
                  </strong>
                </div>
              </div>

              <div className="route-detail-grid">
                <div className="route-detail-main">
                  <div className="detail-section-head">
                    <h4>Journey timeline</h4>
                    <span>{selectedRoute.legs.length} legs</span>
                  </div>
                  <div className="leg-timeline">
                    {selectedRoute.legs.map((leg, index) => (
                      <article key={`${leg.from}-${leg.to}-${index}`} className="leg-card">
                        <span className={`leg-mode ${leg.mode}`}>
                          <ModeSymbol mode={leg.mode} />
                          {MODE_LABELS[leg.mode] || leg.mode}
                        </span>
                        <div className="leg-body">
                          <strong>
                            {leg.from} → {leg.to}
                          </strong>
                          <p>{leg.service}</p>
                          <div className="leg-meta">
                            <span>{durationText(leg.durationMin)}</span>
                            <span>₹{leg.fareInr}</span>
                            <span>{leg.distanceKm} km</span>
                            <span>{leg.frequency}</span>
                          </div>
                          {leg.note && <p className="leg-note">{leg.note}</p>}
                        </div>
                      </article>
                    ))}
                  </div>
                </div>

                <aside className="route-insights">
                  <div className="route-notes">
                    <div>
                      <h4>Why this works</h4>
                      <ul>
                        {selectedRoute.highlights.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h4>Before you go</h4>
                      <ul>
                        {selectedRoute.warnings.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div className="rank-reasons">
                      <h4>Why it was ranked here</h4>
                      <ul>
                        {selectedRoute.rankReasons.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    {selectedRoute.sourceFreshness?.state && (
                      <div className="source-freshness">
                        Source checks: <strong>{selectedRoute.sourceFreshness.state}</strong>
                        <span> · reachability only, not live schedule confirmation</span>
                      </div>
                    )}
                    {selectedRoute.overlayApplied && (
                      <div className="source-freshness">
                        Licensed local export: <strong>{selectedRoute.overlayAdjustments}</strong>
                        <span> leg(s) adjusted</span>
                      </div>
                    )}
                  </div>

                  <div className="route-feedback">
                    <div>
                      <span className="planner-eyebrow">Help the local ranker learn</span>
                      <h4>Was this a good choice?</h4>
                    </div>
                    <div className="route-feedback-actions">
                      <button
                        type="button"
                        className="preference-chip"
                        disabled={feedbackBusy}
                        onClick={() => sendFeedback("worked")}
                      >
                        Worked well
                      </button>
                      <button
                        type="button"
                        className="preference-chip"
                        disabled={feedbackBusy}
                        onClick={() => sendFeedback("failed")}
                      >
                        Not ideal
                      </button>
                      {feedbackStatus && (
                        <span className="feedback-status" role="status" aria-live="polite">
                          {feedbackStatus}
                        </span>
                      )}
                    </div>
                  </div>
                </aside>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
