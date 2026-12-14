"""Small local demo: click a point, pick a date, and see the model's rating.

Run with:
    streamlit run app.py

With a Denmark checkpoint (fetch_bulk.py data, by default checkpoints/dk_full.pt) it uses radar, so
cloudy dates work too, and needs no account. Funen checkpoints (fetch_sentinel.py data) need .env with CDSE credentials
(each new point and date downloads one Sentinel-2 patch from the free monthly quota).
Results are cached, so clicking the same point and date again costs nothing.
"""

from datetime import date as Date
from datetime import timedelta

import folium
import streamlit as st
from streamlit_folium import st_folium

from fetch_bulk import DENMARK_BBOX
from fetch_sentinel import FUNEN_BBOX
from predict import load_model, predict_location

WEATHER_LAG_DAYS = 6  # the weather archive runs about 5 days behind
INPUT_LABELS = {
    "precip_1d": ("Rain, last day", "mm"), "precip_3d": ("Rain, 3 days", "mm"),
    "precip_7d": ("Rain, 7 days", "mm"), "precip_14d": ("Rain, 14 days", "mm"),
    "precip_30d": ("Rain, 30 days", "mm"), "api_30d": ("Antecedent precipitation index", "mm"),
    "et0_7d": ("Evapotranspiration, 7 days", "mm"), "et0_30d": ("Evapotranspiration, 30 days", "mm"),
    "water_balance_30d": ("Rain minus evapotranspiration, 30 days", "mm"),
    "temp_mean_7d": ("Mean temperature, 7 days", "°C"), "frost_days_14d": ("Frost days, 14 days", "days"),
    "snowfall_14d": ("Snowfall, 14 days", "cm"), "clay": ("Clay", "fraction"), "sand": ("Sand", "fraction"),
    "bulk_density": ("Bulk density", "g/cm³"), "organic_matter": ("Organic matter", "fraction"),
}

st.set_page_config(page_title="Off-road trafficability", layout="wide")


@st.cache_resource
def cached_model(path):
    return load_model(path)


@st.cache_data(show_spinner=False, max_entries=50)
def cached_prediction(path, lat, lon, target_date, search_days):
    model, checkpoint = cached_model(path)
    try:
        return predict_location(model, checkpoint, lat, lon, target_date, search_days), None
    except SystemExit as error:  # predict.py reports "no clear image" and similar this way
        return None, str(error)
    except Exception as error:  # network or quota problems
        return None, f"{type(error).__name__}: {error}"


def show_result(column, result, error, heading):
    with column:
        st.subheader(heading)
        if error:
            st.error(error)
            return
        if result.get("optical_date", "old") is None:
            caption = f"Sentinel-1 radar, {result['image_date']}: cloudy, no clear optical image (false colour)"
        elif "optical_date" in result:
            caption = f"Sentinel-2, {result['optical_date']} with radar from {result['image_date']}"
        else:
            caption = f"Sentinel-2, {result['image_date']}"
        st.image(result["rgb"], caption=caption + " (640 m across)", use_container_width=True)
        safe = result["label"] == "safe"
        (st.success if safe else st.warning)(
            f"**{result['label'].upper()}** - P(safe) = {result['prob_safe']:.2f} "
            f"(safe if >= {result['threshold']:.2f})"
        )
        st.metric("Soil strength", result["strength_text"])
        st.caption(f"The reference tractor wheel presses {result['wheel_stress_kpa']:.1f} kPa. "
                   "The soil must hold more than that to be safe.")
        if result.get("inputs"):
            rows = [{"Input": INPUT_LABELS.get(name, (name, ""))[0], "Value": round(value, 3),
                     "Unit": INPUT_LABELS.get(name, ("", ""))[1]}
                    for name, value in result["inputs"].items() if name not in ("doy_sin", "doy_cos")]
            with st.expander("Weather and soil inputs used"):
                st.dataframe(rows, hide_index=True, use_container_width=True)


st.title("Off-road trafficability")
st.caption(
    "A student prototype. Labels are modelled from soil maps and reanalysis moisture, not measured in the field, "
    "so treat the result as a rough estimate and never as a safety decision."
)

with st.sidebar:
    checkpoint_path = st.text_input("Checkpoint", "checkpoints/dk_full.pt")
    latest = Date.today() - timedelta(days=WEATHER_LAG_DAYS)
    first_date = st.date_input("Date", min(Date(2026, 3, 15), latest), max_value=latest)
    compare = st.checkbox("Compare with a second date")
    second_date = st.date_input("Second date", min(Date(2026, 7, 15), latest), max_value=latest) if compare else None
    search_days = st.slider("Search for an image within ± days", 3, 30, 15)
    st.markdown("Denmark checkpoints use free Planetary Computer images. Older Funen checkpoints download "
                "from Copernicus and use some of the free quota.")

try:
    model, checkpoint = cached_model(checkpoint_path)
except FileNotFoundError:
    st.error(f"Checkpoint {checkpoint_path} not found. Train one with train.py --data real first.")
    st.stop()
if checkpoint.get("data") != "real":
    st.error("This checkpoint was trained on synthetic data. Pick a real-data checkpoint.")
    st.stop()

area = "Denmark" if checkpoint.get("bulk") else "Funen"
west, south, east, north = DENMARK_BBOX if checkpoint.get("bulk") else FUNEN_BBOX
st.markdown(f"**Click a field on the map.** The model was trained on {area}; points outside it are less reliable.")
fmap = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=7 if checkpoint.get("bulk") else 10,
                  tiles="OpenStreetMap")
folium.Rectangle([[south, west], [north, east]], color="#3b6ea5", weight=1, fill=False,
                 tooltip="Training area").add_to(fmap)
point = st.session_state.get("point")
if point:
    folium.Marker(point).add_to(fmap)
clicked = st_folium(fmap, height=420, use_container_width=True, returned_objects=["last_clicked"])
if clicked and clicked.get("last_clicked"):
    new_point = (round(clicked["last_clicked"]["lat"], 5), round(clicked["last_clicked"]["lng"], 5))
    if new_point != point:
        st.session_state["point"] = new_point
        st.rerun()

if not point:
    st.info("No point selected yet.")
    st.stop()

lat, lon = point
st.write(f"Selected point: lat {lat}, lon {lon}")
if not (west <= lon <= east and south <= lat <= north):
    st.warning(f"This point is outside the {area} training area.")

dates = [first_date] + ([second_date] if second_date else [])
columns = st.columns(len(dates))
for column, day in zip(columns, dates):
    with st.spinner(f"Fetching images for {day} ..."):
        result, error = cached_prediction(checkpoint_path, lat, lon, day.isoformat(), search_days)
    show_result(column, result, error, f"Target date {day}")
