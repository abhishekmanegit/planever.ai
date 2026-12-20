from __future__ import annotations

from backend.trip_intent import parse_trip_query


def test_parse_trip_query_handles_preferences_and_filters() -> None:
    intent = parse_trip_query("cheapest family route from Hatkangale to Tirupati avoiding buses")
    assert intent.origin == "hatkanagale"
    assert intent.destination == "tirupati"
    assert intent.preference == "cheapest"
    assert intent.traveler_profile == "family"
    assert intent.avoid_modes == ["bus"]
    assert "lowest fare" in intent.summary


def test_parse_trip_query_handles_via_reach_and_hindi_phrases() -> None:
    via_intent = parse_trip_query("fast route from Pune to Tirupati via Miraj and Hubballi by train")
    assert via_intent.origin == "pune"
    assert via_intent.destination == "tirupati"
    assert via_intent.via == ["miraj", "hubballi"]
    assert via_intent.require_modes == ["train"]

    reach_intent = parse_trip_query("how to reach Tirumala Temple from Renigunta")
    assert reach_intent.origin == "renigunta"
    assert reach_intent.destination == "tirupati_temple"

    hindi_intent = parse_trip_query("hatkanagale se tirupati")
    assert hindi_intent.origin == "hatkanagale"
    assert hindi_intent.destination == "tirupati"


def test_parse_trip_query_handles_empty_and_unknown_place() -> None:
    assert parse_trip_query("").origin is None
    assert parse_trip_query("from nowhere to nowhere").origin is None
