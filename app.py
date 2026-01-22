import json
import streamlit as st
from pathlib import Path
from roamy_core import TripPlanner, visualize_trip, sample_pois, sample_restaurants
from streamlit_folium import st_folium


st.set_page_config(page_title="ROAMY Trip Planner", layout="wide")
st.title("ROAMY — Trip Planner (Streamlit)")

st.sidebar.header("Input")

uploaded_pois = st.sidebar.file_uploader("Upload POIs JSON", type=["json"], key="pois_uploader")
uploaded_rests = st.sidebar.file_uploader("Upload Restaurants JSON", type=["json"], key="rests_uploader")

data_dir = Path(__file__).parent / "data"

def load_json_uploaded(uploaded):
    try:
        return json.load(uploaded) if uploaded is not None else None
    except Exception as e:
        st.sidebar.error(f"Failed to parse uploaded JSON: {e}")
        return None

pois = load_json_uploaded(uploaded_pois)
if pois is None:
    sample_pois_path = data_dir / "sample_pois.json"
    if sample_pois_path.exists():
        pois = json.loads(sample_pois_path.read_text())
    else:
        pois = sample_pois

restaurants = load_json_uploaded(uploaded_rests)
if restaurants is None:
    sample_rests_path = data_dir / "sample_restaurants.json"
    if sample_rests_path.exists():
        restaurants = json.loads(sample_rests_path.read_text())
    else:
        restaurants = []

days = st.sidebar.slider("Days", 1, 14, 3)
max_hours = st.sidebar.slider("Max hours per day", 4, 14, 10)

start_city_input = st.sidebar.text_input("Start city label (optional)")
start_city = int(start_city_input) if start_city_input.isdigit() else None

if "plan" not in st.session_state:
    st.session_state.plan = None

if st.sidebar.button("Plan Trip"):
    planner = TripPlanner(pois=pois, restaurants=restaurants)
    st.session_state.plan = planner.plan_trip(days=days, max_hours_per_day=max_hours, start_city=start_city)
    st.success("Plan generated")

if st.session_state.plan:
    plan = st.session_state.plan
    for day in plan:
        st.subheader(f"Day {day['day']}")
        if day["pois"]:
            st.write("POIs:")
            for p in day["pois"]:
                st.write(f"- {p.get('name','(no name)')} — {p.get('visit_time','?')}h")
        else:
            st.write("No POIs for this day")

        if day.get("restaurants"):
            st.write("Recommended restaurants:")
            for r in day["restaurants"]:
                st.write(f"- {r.get('name')} ⭐ {r.get('rating')} ({r.get('reviews','?')} reviews)")

    m = visualize_trip(plan)
    st.write("Map:")
    st_folium(m, width=900)
else:
    st.info("Upload POIs/Restaurants JSON or use sample data, then click 'Plan Trip'.")
