import { useEffect, useId, useRef, useState } from "react";
import {
  getGlobalPlaceSuggestions,
  getNearbyPlaces,
  getPlaceSuggestions,
} from "../api";

function suggestionKey(place) {
  return `${place.name.toLowerCase()}|${(place.label || place.state || "").toLowerCase()}`;
}

export default function PlaceAutocomplete({
  id,
  label,
  value,
  onChange,
  placeholder,
  ariaLabel,
  enableCurrentLocation = false,
}) {
  const generatedId = useId();
  const inputId = id || generatedId;
  const listId = `${inputId}-suggestions`;
  const inputRef = useRef(null);
  const [focused, setFocused] = useState(false);
  const [open, setOpen] = useState(false);
  const [suggestions, setSuggestions] = useState([]);
  const [activeIndex, setActiveIndex] = useState(-1);
  const [searching, setSearching] = useState(false);
  const [locating, setLocating] = useState(false);
  const [status, setStatus] = useState("");
  const [announcement, setAnnouncement] = useState("");

  const menuItems = enableCurrentLocation
    ? [{ kind: "current" }, ...suggestions.map((place) => ({ kind: "place", place }))]
    : suggestions.map((place) => ({ kind: "place", place }));
  const locationOptionOffset = enableCurrentLocation ? 1 : 0;

  useEffect(() => {
    if (!focused) {
      setOpen(false);
      setActiveIndex(-1);
      setSearching(false);
      setSuggestions([]);
      return undefined;
    }

    const controller = new AbortController();
    const query = value.trim();
    setOpen(true);
    setSearching(true);
    const timer = window.setTimeout(async () => {
      let localPlaces = [];
      try {
        const local = await getPlaceSuggestions(query, {
          limit: 8,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        localPlaces = local.suggestions || [];
        setSuggestions(localPlaces);
        setActiveIndex(-1);
        setSearching(false);
      } catch (error) {
        if (controller.signal.aborted || error.name === "AbortError") return;
        setSuggestions([]);
        setSearching(false);
      }

      if (query.length < 2) return;
      try {
        const global = await getGlobalPlaceSuggestions(query, {
          limit: 6,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        const known = new Set(localPlaces.map(suggestionKey));
        const extra = (global.suggestions || []).filter(
          (place) => !known.has(suggestionKey(place)),
        );
        if (extra.length) {
          setSuggestions((current) => {
            const keys = new Set(current.map(suggestionKey));
            return [...current, ...extra.filter((place) => !keys.has(suggestionKey(place)))];
          });
        }
      } catch (error) {
        if (controller.signal.aborted || error.name === "AbortError") return;
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    }, 140);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [focused, value]);

  useEffect(() => {
    if (!focused || !open) {
      setAnnouncement("");
      return;
    }
    if (searching) {
      setAnnouncement("Searching places.");
      return;
    }
    if (suggestions.length) {
      setAnnouncement(
        `${suggestions.length} place suggestion${suggestions.length === 1 ? "" : "s"} available. Use the arrow keys to browse.`,
      );
      return;
    }
    setAnnouncement("No places found.");
  }, [focused, open, searching, suggestions.length]);

  function selectPlace(place, message = "") {
    const useNearest = place.source === "OpenStreetMap" && Boolean(place.nearestPlace);
    onChange(useNearest ? place.nearestPlace : place.name);
    setFocused(false);
    setOpen(false);
    setSuggestions([]);
    setActiveIndex(-1);
    setSearching(false);
    setStatus(
      message ||
        (useNearest
          ? `${place.name}: using nearest supported stop ${place.nearestPlace} (${place.distanceKm} km away)`
          : ""),
    );
    inputRef.current?.blur();
  }

  function handleKeyDown(event) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setOpen(true);
      setActiveIndex((current) =>
        menuItems.length ? (current + 1) % menuItems.length : -1,
      );
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      setOpen(true);
      setActiveIndex((current) =>
        menuItems.length
          ? current <= 0
            ? menuItems.length - 1
            : current - 1
          : -1,
      );
      return;
    }
    if (event.key === "Enter" && open && menuItems[activeIndex]) {
      event.preventDefault();
      const item = menuItems[activeIndex];
      if (item.kind === "current") useCurrentLocation();
      else selectPlace(item.place);
      return;
    }
    if (event.key === "Escape" && open) {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      setActiveIndex(-1);
    }
  }

  function useCurrentLocation() {
    if (locating) return;
    if (!navigator.geolocation) {
      setStatus("Location is unavailable in this browser.");
      return;
    }

    setOpen(false);
    setFocused(false);
    setActiveIndex(-1);
    setLocating(true);
    setStatus("Finding your location...");
    navigator.geolocation.getCurrentPosition(
      async (position) => {
        try {
          const result = await getNearbyPlaces(
            {
              lat: position.coords.latitude,
              lon: position.coords.longitude,
            },
            { limit: 1 },
          );
          const place = result.places?.[0];
          if (!place) {
            setStatus("No supported stop nearby.");
            return;
          }
          selectPlace(
            place,
            `Nearest supported stop: ${place.name} (${place.distanceKm} km away)`,
          );
        } catch (error) {
          setStatus(error.message || "Could not find a nearby stop.");
        } finally {
          setLocating(false);
        }
      },
      (error) => {
        setLocating(false);
        setStatus(
          error.code === 1 ? "Location permission denied." : "Could not read your location.",
        );
      },
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 60000 },
    );
  }

  return (
    <div className="planner-field place-autocomplete">
      <div className="place-field-head">
        <label htmlFor={inputId}>{label}</label>
      </div>
      <div className="place-input-wrap">
        <input
          ref={inputRef}
          id={inputId}
          value={value}
          onChange={(event) => {
            onChange(event.target.value);
            setStatus("");
          }}
          onFocus={() => setFocused(true)}
          onBlur={() => window.setTimeout(() => setFocused(false), 120)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          aria-label={ariaLabel || label}
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-busy={searching}
          aria-describedby={`${inputId}-status`}
          aria-activedescendant={
            activeIndex >= 0 && menuItems[activeIndex]
              ? `${listId}-${activeIndex}`
              : undefined
          }
          autoComplete="off"
        />
        {open && (
          <ul
            className="place-suggestions"
            id={listId}
            role="listbox"
            aria-label={`${label} suggestions`}
            onMouseDown={(event) => event.preventDefault()}
          >
            {enableCurrentLocation && (
              <li
                id={`${listId}-0`}
                role="option"
                aria-selected={activeIndex === 0}
                className={`place-suggestion place-current-option ${
                  activeIndex === 0 ? "active" : ""
                } ${locating ? "locating" : ""}`}
                onClick={useCurrentLocation}
              >
                <strong>{locating ? "Finding your location..." : "Use my current location"}</strong>
                <small>Choose the nearest supported stop automatically</small>
              </li>
            )}
            {searching && suggestions.length === 0 && (
              <li className="place-empty" role="presentation">
                Searching places...
              </li>
            )}
            {!searching && suggestions.length === 0 && (
              <li className="place-empty" role="presentation">
                No places found
              </li>
            )}
            {suggestions.map((place, index) => (
              <li
                key={place.id}
                id={`${listId}-${index + locationOptionOffset}`}
                role="option"
                aria-selected={index + locationOptionOffset === activeIndex}
                className={`place-suggestion ${
                  index + locationOptionOffset === activeIndex ? "active" : ""
                }`}
                onClick={() => selectPlace(place)}
              >
                <strong>{place.name}</strong>
                <small>
                  {place.source === "OpenStreetMap"
                    ? `Near ${place.nearestPlace} · ${place.label} · ${place.distanceKm} km · OpenStreetMap`
                    : `Supported stop · ${place.label || place.state}`}
                </small>
              </li>
            ))}
          </ul>
        )}
      </div>
      <small
        className="place-field-status"
        id={`${inputId}-status`}
        role="status"
        aria-live="polite"
      >
        {status}
      </small>
      <span className="sr-only" role="status" aria-live="polite">
        {announcement}
      </span>
    </div>
  );
}
