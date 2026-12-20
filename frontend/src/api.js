const API_BASE =
  import.meta.env.VITE_API_BASE ?? (import.meta.env.DEV ? "/api" : "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body.detail) detail = body.detail;
    } catch {
      detail = response.statusText || detail;
    }
    throw new Error(detail);
  }

  return response.json();
}

export function getHealth() {
  return request("/health");
}

export function getModelInfo() {
  return request("/model/info");
}

export function getTrainingStatus() {
  return request("/training/status");
}

export function sendChat(payload, options = {}) {
  return request("/chat", {
    method: "POST",
    body: JSON.stringify(payload),
    signal: options.signal,
  });
}

export function planTrip(payload) {
  return request("/plan_trip", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function sendRouteFeedback(payload) {
  return request("/route_feedback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getRouteFeedbackStats() {
  return request("/route_feedback/stats");
}

export function getPlaceSuggestions(query, options = {}) {
  const params = new URLSearchParams({ q: query, limit: String(options.limit ?? 8) });
  return request(`/place_suggestions?${params.toString()}`, {
    signal: options.signal,
  });
}

export function getGlobalPlaceSuggestions(query, options = {}) {
  const params = new URLSearchParams({ q: query, limit: String(options.limit ?? 6) });
  return request(`/geocode_suggestions?${params.toString()}`, {
    signal: options.signal,
  });
}

export function getNearbyPlaces({ lat, lon }, options = {}) {
  const params = new URLSearchParams({
    lat: String(lat),
    lon: String(lon),
    limit: String(options.limit ?? 1),
  });
  return request(`/nearby_places?${params.toString()}`, {
    signal: options.signal,
  });
}
