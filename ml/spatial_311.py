"""Pure-Python helpers for 500m NYC 311 proximity and leak-free rolling windows.

The gold mart computes the same Haversine distance and strictly-prior windows
in PostgreSQL. These helpers exist so unit tests can lock the geometry and
window rules without a live warehouse.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Iterable, Mapping, Sequence

EARTH_RADIUS_M = 6_371_000.0
PROXIMITY_METERS = 500.0
BBOX_LAT_DELTA = 0.005
BBOX_LON_DELTA = 0.007
CATCH_BASIN_TOKEN = "catch basin"


def haversine_meters(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Great-circle distance in meters using the same formula as the mart SQL."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    hav = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(hav)))


def in_proximity_bbox(
    sensor_lat: float,
    sensor_lon: float,
    ticket_lat: float,
    ticket_lon: float,
) -> bool:
    return (
        abs(ticket_lat - sensor_lat) <= BBOX_LAT_DELTA
        and abs(ticket_lon - sensor_lon) <= BBOX_LON_DELTA
    )


def is_within_500m(
    sensor_lat: float,
    sensor_lon: float,
    ticket_lat: float,
    ticket_lon: float,
) -> bool:
    if not in_proximity_bbox(sensor_lat, sensor_lon, ticket_lat, ticket_lon):
        return False
    return haversine_meters(sensor_lat, sensor_lon, ticket_lat, ticket_lon) <= PROXIMITY_METERS


def is_catch_basin_descriptor(descriptor: str | None) -> bool:
    if not descriptor:
        return False
    return CATCH_BASIN_TOKEN in descriptor.lower()


def strictly_prior_rolling_sum(
    daily_counts: Sequence[int],
    window: int,
) -> list[int]:
    """Sum the previous ``window`` days, excluding the current day."""
    if window <= 0:
        raise ValueError("window must be a positive integer")
    rolled: list[int] = []
    for index in range(len(daily_counts)):
        start = max(0, index - window)
        rolled.append(int(sum(daily_counts[start:index])))
    return rolled


def nearby_ticket_counts_by_date(
    sensor_lat: float,
    sensor_lon: float,
    tickets: Iterable[Mapping[str, object]],
) -> dict[date, dict[str, int]]:
    """Aggregate matched tickets to ticket_date before any rolling window."""
    daily: dict[date, dict[str, int]] = {}
    for ticket in tickets:
        latitude = ticket.get("latitude")
        longitude = ticket.get("longitude")
        ticket_date = ticket.get("ticket_date")
        if latitude is None or longitude is None or ticket_date is None:
            continue
        if not is_within_500m(
            sensor_lat,
            sensor_lon,
            float(latitude),
            float(longitude),
        ):
            continue
        if isinstance(ticket_date, date):
            day = ticket_date
        else:
            day = date.fromisoformat(str(ticket_date)[:10])
        bucket = daily.setdefault(day, {"tickets": 0, "catch_basin": 0})
        bucket["tickets"] += 1
        if is_catch_basin_descriptor(str(ticket.get("descriptor") or "")):
            bucket["catch_basin"] += 1
    return daily


def rolling_311_features_for_spine(
    obs_dates: Sequence[date],
    daily_counts: Mapping[date, Mapping[str, int]],
) -> list[dict[str, int]]:
    """Left-join daily nearby counts onto a consecutive date spine, then roll."""
    if not obs_dates:
        return []
    start = min(obs_dates) - timedelta(days=90)
    end = max(obs_dates)
    calendar: list[date] = []
    cursor = start
    while cursor <= end:
        calendar.append(cursor)
        cursor += timedelta(days=1)
    tickets_on_day = [int(daily_counts.get(day, {}).get("tickets", 0)) for day in calendar]
    catch_on_day = [int(daily_counts.get(day, {}).get("catch_basin", 0)) for day in calendar]
    rolled_7 = strictly_prior_rolling_sum(tickets_on_day, 7)
    rolled_30 = strictly_prior_rolling_sum(tickets_on_day, 30)
    rolled_90 = strictly_prior_rolling_sum(tickets_on_day, 90)
    rolled_catch_30 = strictly_prior_rolling_sum(catch_on_day, 30)
    by_date = {
        day: {
            "nearby_311_tickets_500m_7d": rolled_7[index],
            "nearby_311_tickets_500m_30d": rolled_30[index],
            "nearby_311_tickets_500m_90d": rolled_90[index],
            "nearby_311_catch_basin_500m_30d": rolled_catch_30[index],
        }
        for index, day in enumerate(calendar)
    }
    return [by_date[day] for day in obs_dates]
