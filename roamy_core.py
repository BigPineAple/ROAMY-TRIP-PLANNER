import math
import numpy as np
from sklearn.cluster import DBSCAN
import folium


def haversine_point(p1, p2):
    R = 6371
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def distance_to_route(point, route_pois):
    return min(
        haversine_point(
            (point["lat"], point["lng"]),
            (p["lat"], p["lng"])
        )
        for p in route_pois
    )


def estimate_eps_km(pois):
    if len(pois) <= 1:
        return 10.0

    dists = []
    for i in range(len(pois)):
        for j in range(i + 1, len(pois)):
            dists.append(
                haversine_point(
                    (pois[i]["lat"], pois[i]["lng"]),
                    (pois[j]["lat"], pois[j]["lng"])
                )
            )

    base_eps = np.percentile(dists, 25)

    lats = [p["lat"] for p in pois]
    lngs = [p["lng"] for p in pois]
    spatial_diameter = haversine_point(
        (min(lats), min(lngs)),
        (max(lats), max(lngs))
    )

    if spatial_diameter < 200:
        scale, bounds = 1.2, (5, 30)
    elif spatial_diameter < 800:
        scale, bounds = 1.5, (10, 80)
    else:
        scale, bounds = 2.0, (30, 300)

    eps = base_eps * scale
    return max(bounds[0], min(bounds[1], eps))


def cluster_pois_to_cities(pois, eps_km=None):
    if eps_km is None:
        eps_km = estimate_eps_km(pois)

    coords = np.array([[p["lat"], p["lng"]] for p in pois])

    clustering = DBSCAN(
        eps=eps_km / 6371,
        min_samples=1,
        metric="haversine"
    ).fit(np.radians(coords))

    cities = {}
    for label, poi in zip(clustering.labels_, pois):
        cities.setdefault(label, []).append(poi)

    return cities


def city_centroid(pois):
    return {
        "lat": sum(p["lat"] for p in pois) / len(pois),
        "lng": sum(p["lng"] for p in pois) / len(pois)
    }


def city_distance(c1, c2):
    return haversine_point(
        (c1["lat"], c1["lng"]),
        (c2["lat"], c2["lng"])
    )


def city_tsp_fixed_start(cities, start_label):
    unvisited = cities.copy()
    route = [start_label]
    current = unvisited.pop(start_label)

    while unvisited:
        next_label = min(
            unvisited,
            key=lambda k: city_distance(
                current["centroid"],
                unvisited[k]["centroid"]
            )
        )
        route.append(next_label)
        current = unvisited.pop(next_label)

    return route


def route_cost(route, cities):
    return sum(
        city_distance(
            cities[route[i]]["centroid"],
            cities[route[i+1]]["centroid"]
        )
        for i in range(len(route) - 1)
    )


def city_tsp_auto_start(cities):
    best_route, best_cost = None, float("inf")
    for start in cities:
        route = city_tsp_fixed_start(cities, start)
        cost = route_cost(route, cities)
        if cost < best_cost:
            best_cost, best_route = cost, route
    return best_route


def sort_pois_by_distance(pois):
    if not pois:
        return []

    route = [pois[0]]
    remaining = pois[1:]

    while remaining:
        last = route[-1]
        next_poi = min(
            remaining,
            key=lambda p: haversine_point(
                (last["lat"], last["lng"]),
                (p["lat"], p["lng"])
            )
        )
        route.append(next_poi)
        remaining.remove(next_poi)

    return route


def recommend_restaurants_for_day(
    day_pois,
    restaurants,
    max_distance_km=1.0,
    min_rating=4.4,
    min_reviews=100,
    top_k=2,
):
    if not day_pois:
        return []

    candidates = []

    for r in restaurants:
        if r.get("rating", 0) < min_rating:
            continue
        if r.get("reviews", 0) < min_reviews:
            continue

        dist = distance_to_route(r, day_pois)
        if dist > max_distance_km:
            continue

        score = (
            r["rating"] * 2
            + math.log(r["reviews"])
            - dist * 2
        )

        candidates.append((score, r))

    candidates.sort(reverse=True, key=lambda x: x[0])

    return [r for _, r in candidates[:top_k]]


class TripPlanner:
    def __init__(self, pois, restaurants=None):
        self.pois = pois
        self.restaurants = restaurants or []

    def _cluster_cities(self):
        clusters = cluster_pois_to_cities(self.pois)
        return {
            k: {
                "pois": v,
                "centroid": city_centroid(v)
            }
            for k, v in clusters.items()
        }

    def _city_route(self, cities, start_city=None):
        return (
            city_tsp_fixed_start(cities, start_city)
            if start_city is not None
            else city_tsp_auto_start(cities)
        )

    def _estimate_micro_eps(self, city_pois):
        if len(city_pois) <= 1:
            return 0.5

        dists = []
        for i in range(len(city_pois)):
            for j in range(i + 1, len(city_pois)):
                dists.append(
                    haversine_point(
                        (city_pois[i]["lat"], city_pois[i]["lng"]),
                        (city_pois[j]["lat"], city_pois[j]["lng"])
                    )
                )

        base = np.percentile(dists, 20)
        return min(max(base * 0.8, 0.3), 1.5)

    def _cluster_city_areas(self, city_pois):
        eps = self._estimate_micro_eps(city_pois)
        coords = np.array([[p["lat"], p["lng"]] for p in city_pois])

        clustering = DBSCAN(
            eps=eps / 6371,
            min_samples=1,
            metric="haversine"
        ).fit(np.radians(coords))

        areas = {}
        for label, poi in zip(clustering.labels_, city_pois):
            areas.setdefault(label, []).append(poi)

        return areas

    def _sort_city_pois(self, city_pois):
        if len(city_pois) <= 6:
            return sort_pois_by_distance(city_pois)

        areas = self._cluster_city_areas(city_pois)
        area_nodes = {
            k: {"centroid": city_centroid(v)}
            for k, v in areas.items()
        }

        area_route = city_tsp_auto_start(area_nodes)

        ordered = []
        for a in area_route:
            ordered.extend(sort_pois_by_distance(areas[a]))

        return ordered

    def plan_trip(self, days, max_hours_per_day=12, start_city=None):
        cities = self._cluster_cities()
        city_route = self._city_route(cities, start_city)

        itinerary, day = [], 0

        for label in city_route:
            pois = self._sort_city_pois(cities[label]["pois"])
            i = 0

            while i < len(pois) and day < days:
                hours, day_plan = 0, []

                while i < len(pois):
                    vt = pois[i].get("visit_time", 1.0)
                    if hours + vt <= max_hours_per_day:
                        day_plan.append(pois[i])
                        hours += vt
                        i += 1
                    else:
                        break

                itinerary.append(day_plan)
                day += 1

        while len(itinerary) < days:
            itinerary.append([])

        final_plan = []

        for day_idx, day_pois in enumerate(itinerary):
            day_info = {
                "day": day_idx + 1,
                "pois": day_pois,
                "restaurants": recommend_restaurants_for_day(
                    day_pois,
                    self.restaurants
                )
            }
            final_plan.append(day_info)

        return final_plan


def visualize_trip(plan, city_route=None):
    all_pois = [p for day in plan for p in day["pois"]]
    if not all_pois:
        return folium.Map(location=[0, 0], zoom_start=2)

    avg_lat = sum(p["lat"] for p in all_pois) / len(all_pois)
    avg_lng = sum(p["lng"] for p in all_pois) / len(all_pois)

    m = folium.Map(location=[avg_lat, avg_lng], zoom_start=12)

    colors = [
        "red", "blue", "green", "purple", "orange",
        "darkred", "cadetblue", "darkgreen", "pink"
    ]

    for day_idx, day in enumerate(plan):
        color = colors[day_idx % len(colors)]
        pois = day["pois"]

        if not pois:
            continue

        for p in pois:
            folium.CircleMarker(
                location=[p["lat"], p["lng"]],
                radius=5,
                color=color,
                fill=True,
                fill_opacity=0.9,
                popup=p.get("name", "POI")
            ).add_to(m)

        poi_coords = [(p["lat"], p["lng"]) for p in pois]
        if len(poi_coords) > 1:
            folium.PolyLine(
                poi_coords,
                color=color,
                weight=3,
                opacity=0.7,
                dash_array="5,5"
            ).add_to(m)

        for r in day.get("restaurants", []):
            folium.Marker(
                location=[r["lat"], r["lng"]],
                icon=folium.Icon(color="darkblue", icon="cutlery", prefix="fa"),
                popup=f"{r.get('name','Restaurant')} ⭐{r.get('rating','?')}"
            ).add_to(m)

    if city_route and len(city_route) > 1:
        folium.PolyLine(
            city_route,
            color="black",
            weight=4,
            opacity=0.6
        ).add_to(m)

    return m


# Sample data (from notebook) for quick testing
sample_pois  = [
    {
        "name": "CN Tower",
        "category": "landmark",
        "lat": 43.6426,
        "lng": -79.3871,
        "visit_time": 2.0
    },
    {
        "name": "Royal Ontario Museum",
        "category": "museum",
        "lat": 43.6677,
        "lng": -79.3948,
        "visit_time": 2.5
    },
    {
        "name": "St. Lawrence Market",
        "category": "market",
        "lat": 43.6487,
        "lng": -79.3717,
        "visit_time": 2.0
    },
    {
        "name": "Toronto Islands (Centre Island)",
        "category": "nature",
        "lat": 43.6211,
        "lng": -79.3786,
        "visit_time": 3.0
    },
    {
        "name": "Ripley's Aquarium of Canada",
        "category": "aquarium",
        "lat": 43.6426,
        "lng": -79.3858,
        "visit_time": 2.0
    },
    {
        "name": "Distillery Historic District",
        "category": "historic",
        "lat": 43.6504,
        "lng": -79.3597,
        "visit_time": 2.0
    },
    {
        "name": "High Park",
        "category": "park",
        "lat": 43.6465,
        "lng": -79.4637,
        "visit_time": 2.5
    },
    {
        "name": "Casa Loma",
        "category": "historic",
        "lat": 43.6780,
        "lng": -79.4094,
        "visit_time": 2.0
    },
    {
        "name": "Kensington Market",
        "category": "market",
        "lat": 43.6550,
        "lng": -79.4011,
        "visit_time": 2.0
    },
    {
        "name": "Nathan Phillips Square",
        "category": "public_square",
        "lat": 43.6536,
        "lng": -79.3840,
        "visit_time": 1.0
    }
]


sample_restaurants  = [
    {
        "name": "Alo",
        "lat": 43.6485,
        "lng": -79.3940,
        "rating": 4.6,
        "reviews": 2300,
        "price_level": 4,
        "cuisine": ["French", "Contemporary"]
    },
    {
        "name": "Richmond Station",
        "lat": 43.6505,
        "lng": -79.3790,
        "rating": 4.6,
        "reviews": 5400,
        "price_level": 3,
        "cuisine": ["Canadian"]
    },
    {
        "name": "Byblos Downtown",
        "lat": 43.6456,
        "lng": -79.4010,
        "rating": 4.5,
        "reviews": 4200,
        "price_level": 3,
        "cuisine": ["Middle Eastern"]
    },
    {
        "name": "Pai Northern Thai Kitchen",
        "lat": 43.6536,
        "lng": -79.3830,
        "rating": 4.5,
        "reviews": 9500,
        "price_level": 2,
        "cuisine": ["Thai"]
    },
    {
        "name": "George Restaurant",
        "lat": 43.6500,
        "lng": -79.3726,
        "rating": 4.7,
        "reviews": 1800,
        "price_level": 4,
        "cuisine": ["Fine Dining"]
    },
]

