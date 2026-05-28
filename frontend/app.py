import os
from html import escape
from pathlib import Path
from typing import Any

import httpx


STATE_STYLES = {
    "free": {"fill": "#ecfdf3", "line": "#14914f", "text": "#0f6b3a", "label": "FREE"},
    "occupied": {"fill": "#fff1f0", "line": "#c0352b", "text": "#8f2018", "label": "OCCUPIED"},
    "unknown": {"fill": "#fff7df", "line": "#c47a00", "text": "#875700", "label": "UNKNOWN"},
    "blocked": {"fill": "#eef0f3", "line": "#56606b", "text": "#344054", "label": "BLOCKED"},
    "reserved": {"fill": "#eef5ff", "line": "#2f66b3", "text": "#204d86", "label": "RESERVED"},
    "maintenance": {
        "fill": "#f4efff",
        "line": "#725ac1",
        "text": "#503d92",
        "label": "SERVICE",
    },
}


def fetch_json(api_base_url: str, path: str) -> Any:
    response = httpx.get(f"{api_base_url}{path}", timeout=5.0)
    response.raise_for_status()
    return response.json()


def post_json(api_base_url: str, path: str, payload: dict[str, Any]) -> Any:
    response = httpx.post(f"{api_base_url}{path}", json=payload, timeout=10.0)
    response.raise_for_status()
    return response.json()


def slot_bounds(slot: dict[str, Any]) -> tuple[float, float, float, float]:
    points = slot["polygon"]["points"]
    xs = [point["x"] for point in points]
    ys = [point["y"] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def state_counts(states: list[dict[str, Any]]) -> dict[str, int]:
    counts = {state: 0 for state in STATE_STYLES}
    for row in states:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    return counts


def css() -> str:
    return """
    <style>
      :root {
        --ink: #182230;
        --muted: #667085;
        --line: #d0d5dd;
        --surface: #ffffff;
        --band: #f6f8fb;
      }
      .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2rem;
        max-width: 1480px;
      }
      header[data-testid="stHeader"] {
        background: transparent;
      }
      #MainMenu, footer {
        visibility: hidden;
      }
      h1, h2, h3 {
        letter-spacing: 0;
        color: var(--ink);
      }
      .ops-header {
        display: flex;
        justify-content: space-between;
        gap: 24px;
        align-items: flex-start;
        padding: 8px 0 18px 0;
        border-bottom: 1px solid var(--line);
        margin-bottom: 18px;
      }
      .ops-title {
        font-size: 30px;
        line-height: 1.15;
        font-weight: 780;
        color: var(--ink);
        margin: 0;
      }
      .ops-subtitle {
        color: var(--muted);
        margin-top: 7px;
        font-size: 14px;
      }
      .health-pill {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        border: 1px solid var(--line);
        background: var(--surface);
        padding: 9px 12px;
        font-size: 13px;
        font-weight: 700;
        color: var(--ink);
      }
      .health-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #17b26a;
      }
      .health-dot.degraded {
        background: #f79009;
      }
      .health-dot.down {
        background: #d92d20;
      }
      .kpi-row {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 18px;
      }
      .kpi {
        background: var(--surface);
        border: 1px solid var(--line);
        padding: 13px 14px 12px 14px;
        min-height: 92px;
      }
      .kpi-label {
        color: var(--muted);
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
      }
      .kpi-value {
        color: var(--ink);
        font-size: 27px;
        line-height: 1.2;
        font-weight: 820;
        margin-top: 8px;
      }
      .kpi-note {
        color: var(--muted);
        font-size: 12px;
        margin-top: 4px;
      }
      .section-title {
        font-size: 17px;
        font-weight: 760;
        color: var(--ink);
        margin: 0 0 10px 0;
      }
      .panel {
        border: 1px solid var(--line);
        background: var(--surface);
        padding: 16px;
      }
      .legend {
        display: flex;
        flex-wrap: wrap;
        gap: 10px 14px;
        margin: 8px 0 12px 0;
      }
      .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        color: #344054;
        font-size: 12px;
        font-weight: 700;
      }
      .legend-swatch {
        width: 10px;
        height: 10px;
        border: 2px solid;
      }
      @media (max-width: 900px) {
        .ops-header {
          flex-direction: column;
        }
        .kpi-row {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
      }
    </style>
    """


def car_svg() -> str:
    return """
    <svg class="car" viewBox="0 0 120 220" role="img" aria-label="occupied car">
      <rect class="body" x="20" y="16" width="80" height="188" rx="24" />
      <path class="glass" d="M34 58 C40 32 80 32 86 58 L94 94 L26 94 Z" />
      <path class="glass" d="M28 124 L92 124 L84 176 L36 176 Z" />
      <rect class="light" x="35" y="24" width="18" height="8" rx="4" />
      <rect class="light" x="67" y="24" width="18" height="8" rx="4" />
      <circle cx="35" cy="190" r="8" />
      <circle cx="85" cy="190" r="8" />
    </svg>
    """


def legend_html() -> str:
    items = []
    for key in ["free", "occupied", "unknown", "reserved", "blocked", "maintenance"]:
        style = STATE_STYLES[key]
        items.append(
            f"""
            <span class="legend-item">
              <span class="legend-swatch" style="background:{style['fill']}; border-color:{style['line']};"></span>
              {escape(style['label'].title())}
            </span>
            """
        )
    return f"<div class='legend'>{''.join(items)}</div>"


def render_top_down_lot(lot: dict[str, Any]) -> str:
    slots = lot["slots"]
    if not slots:
        return "<div class='panel'>No slot geometry is loaded.</div>"

    bounds = [slot_bounds(slot) for slot in slots]
    min_x = min(bound[0] for bound in bounds)
    min_y = min(bound[1] for bound in bounds)
    max_x = max(bound[2] for bound in bounds)
    max_y = max(bound[3] for bound in bounds)
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)

    html_slots = []
    for slot, bound in zip(slots, bounds, strict=True):
        x1, y1, x2, y2 = bound
        left = ((x1 - min_x) / width) * 100
        top = ((y1 - min_y) / height) * 100
        slot_width = ((x2 - x1) / width) * 100
        slot_height = ((y2 - y1) / height) * 100
        state = slot["state"]
        style = STATE_STYLES.get(state, STATE_STYLES["unknown"])
        body = (
            car_svg()
            if state == "occupied"
            else f'<span class="slot-label">{escape(style["label"])}</span>'
        )
        html_slots.append(
            f"""
            <div class="parking-slot"
                 title="{escape(slot['slot_id'])} - {escape(state)}"
                 style="left:{left:.4f}%; top:{top:.4f}%; width:{slot_width:.4f}%; height:{slot_height:.4f}%;
                        background:{style['fill']}; border-color:{style['line']}; color:{style['text']};">
              <span class="slot-id">{escape(slot["slot_id"])}</span>
              {body}
              <span class="confidence">{slot["confidence"]:.0%}</span>
            </div>
            """
        )

    return f"""
    <style>
      .lot-wrap {{
        border: 1px solid #d0d5dd;
        background: #ffffff;
        padding: 16px;
      }}
      .lot-toolbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        margin-bottom: 10px;
      }}
      .lot-title {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-size: 16px;
        font-weight: 780;
        color: #182230;
      }}
      .lot-subtitle {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-size: 12px;
        color: #667085;
        margin-top: 3px;
      }}
      .lot-surface {{
        position: relative;
        width: 100%;
        height: 720px;
        background:
          linear-gradient(90deg, rgba(255,255,255,0.48) 1px, transparent 1px),
          linear-gradient(0deg, rgba(255,255,255,0.48) 1px, transparent 1px),
          #cbd3dc;
        background-size: 34px 34px;
        border: 1px solid #98a2b3;
        overflow: hidden;
      }}
      .lane {{
        position: absolute;
        top: 0;
        bottom: 0;
        width: 9.5%;
        background: rgba(52, 64, 84, 0.72);
        border-left: 2px solid rgba(255,255,255,0.92);
        border-right: 2px solid rgba(255,255,255,0.92);
      }}
      .lane.l1 {{ left: 31%; }}
      .lane.l2 {{ left: 63%; }}
      .lane-mark {{
        position: absolute;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 2px;
        transform: translateX(-50%);
        background: repeating-linear-gradient(
          to bottom,
          rgba(255,255,255,0.95) 0 18px,
          transparent 18px 34px
        );
      }}
      .parking-slot {{
        position: absolute;
        border: 2px solid;
        box-sizing: border-box;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.45);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }}
      .slot-id {{
        position: absolute;
        top: 3px;
        left: 4px;
        font-size: clamp(7px, 0.65vw, 10px);
        font-weight: 820;
        color: #182230;
      }}
      .slot-label {{
        font-size: clamp(7px, 0.78vw, 12px);
        font-weight: 860;
        letter-spacing: 0;
      }}
      .confidence {{
        position: absolute;
        right: 4px;
        bottom: 3px;
        font-size: clamp(7px, 0.62vw, 9px);
        font-weight: 760;
        color: #475467;
      }}
      .car {{
        width: 54%;
        height: 78%;
        min-width: 18px;
        fill: #182230;
        filter: drop-shadow(0 3px 3px rgba(15, 23, 42, 0.20));
      }}
      .car .glass {{
        fill: #667085;
      }}
      .car .light {{
        fill: #f9fafb;
      }}
      .car circle {{
        fill: #0c111d;
      }}
      @media (max-width: 900px) {{
        .lot-surface {{ height: 620px; }}
        .lot-toolbar {{ flex-direction: column; align-items: flex-start; }}
      }}
    </style>
    <div class="lot-wrap">
      <div class="lot-toolbar">
        <div>
          <div class="lot-title">Top-Down Parking View</div>
          <div class="lot-subtitle">Calibrated slot geometry with live occupancy overlays</div>
        </div>
        {legend_html()}
      </div>
      <div class="lot-surface">
        <div class="lane l1"><div class="lane-mark"></div></div>
        <div class="lane l2"><div class="lane-mark"></div></div>
        {''.join(html_slots)}
      </div>
    </div>
    """


def render_header(health: dict[str, Any]) -> str:
    status = health["status"]
    status_class = "degraded" if status == "degraded" else "down" if status == "down" else ""
    return f"""
    <div class="ops-header">
      <div>
        <div class="ops-title">Parking Operations Console</div>
        <div class="ops-subtitle">Live occupancy, camera health, capture control, and incident review.</div>
      </div>
      <div class="health-pill">
        <span class="health-dot {escape(status_class)}"></span>
        System {escape(status.upper())}
      </div>
    </div>
    """


def render_kpis(
    utilization: dict[str, Any],
    events: list[dict[str, Any]],
    capture_rows: list[dict[str, Any]],
) -> str:
    total = utilization["total_slots"]
    occupied = utilization["occupied_slots"]
    free = utilization["free_slots"]
    unknown = utilization["unknown_slots"]
    utilization_rate = utilization["utilization_rate"] * 100
    running = sum(1 for row in capture_rows if row["running"])
    return f"""
    <div class="kpi-row">
      <div class="kpi"><div class="kpi-label">Utilization</div><div class="kpi-value">{utilization_rate:.1f}%</div><div class="kpi-note">{occupied} of {total} spaces occupied</div></div>
      <div class="kpi"><div class="kpi-label">Free Spaces</div><div class="kpi-value">{free}</div><div class="kpi-note">Available now</div></div>
      <div class="kpi"><div class="kpi-label">Unknown</div><div class="kpi-value">{unknown}</div><div class="kpi-note">Needs camera/model confidence</div></div>
      <div class="kpi"><div class="kpi-label">Capture</div><div class="kpi-value">{running}</div><div class="kpi-note">Active stream workers</div></div>
      <div class="kpi"><div class="kpi-label">Events</div><div class="kpi-value">{len(events)}</div><div class="kpi-note">Latest operational records</div></div>
    </div>
    """


def chart_data(states: list[dict[str, Any]]) -> tuple[list[str], list[int], list[str]]:
    counts = state_counts(states)
    labels = ["free", "occupied", "unknown", "reserved", "blocked", "maintenance"]
    values = [counts.get(label, 0) for label in labels]
    colors = [STATE_STYLES[label]["line"] for label in labels]
    return labels, values, colors


def state_rows(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Space": state["slot_id"],
            "State": state["state"].title(),
            "Confidence": f"{state['confidence']:.0%}",
            "Camera": state["camera_id"],
            "Observed": state["observed_at"],
        }
        for state in states
    ]


def event_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Event": event["id"],
            "Space": event["slot_id"],
            "Type": event["event_type"].replace("_", " ").title(),
            "From": event["previous_state"].title(),
            "To": event["next_state"].title(),
            "Confidence": f"{event['confidence']:.0%}",
            "Time": event["occurred_at"],
        }
        for event in events
    ]


def latest_overlay_files(limit: int = 12) -> list[Path]:
    overlay_dir = Path(os.getenv("PROCESSED_DIR", "data/processed")) / "overlays"
    if not overlay_dir.exists():
        return []
    video_suffixes = {".mp4", ".mov", ".avi"}
    files = [
        path
        for path in overlay_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", *video_suffixes}
    ]
    return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)[:limit]


def resolve_api_media_url(api_base_url: str, uri: str | None) -> str | None:
    if not uri:
        return None
    if uri.startswith(("http://", "https://")):
        return uri
    return f"{api_base_url.rstrip('/')}/{uri.lstrip('/')}"


def main() -> None:
    try:
        import plotly.graph_objects as go
        import streamlit as st
    except ModuleNotFoundError:
        print("Install frontend dependencies with: pip install -r frontend/requirements.txt")
        return

    api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")
    st.set_page_config(page_title="Parking Operations", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(css(), unsafe_allow_html=True)

    try:
        health = fetch_json(api_base_url, "/health")
        utilization = fetch_json(api_base_url, "/analytics/utilization")
        lot = fetch_json(api_base_url, "/lot/topdown")
        states = fetch_json(api_base_url, "/slots/states")
        cameras = fetch_json(api_base_url, "/cameras")
        events = fetch_json(api_base_url, "/events?limit=25")
        capture_rows = fetch_json(api_base_url, "/capture")
    except httpx.HTTPError as exc:
        st.error(f"Backend unavailable: {exc}")
        return

    st.markdown(render_header(health), unsafe_allow_html=True)
    st.markdown(render_kpis(utilization, events, capture_rows), unsafe_allow_html=True)

    left, right = st.columns([2.25, 1], gap="large")
    with left:
        st.html(render_top_down_lot(lot))

    with right:
        st.markdown("<div class='section-title'>Occupancy Mix</div>", unsafe_allow_html=True)
        labels, values, colors = chart_data(states)
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=[label.title() for label in labels],
                    values=values,
                    hole=0.58,
                    marker={"colors": colors, "line": {"color": "#ffffff", "width": 2}},
                    textinfo="label+percent",
                    sort=False,
                )
            ]
        )
        fig.update_layout(
            margin={"l": 0, "r": 0, "t": 6, "b": 0},
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": "Inter, sans-serif", "color": "#344054", "size": 12},
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown("<div class='section-title'>Capture Control</div>", unsafe_allow_html=True)
        camera_options = [camera["id"] for camera in cameras]
        selected_camera = st.selectbox("Camera", camera_options, label_visibility="collapsed")
        col_start, col_stop = st.columns(2)
        with col_start:
            if st.button("Start", width="stretch"):
                post_json(api_base_url, "/capture/start", {"camera_id": selected_camera, "sample_every": 5})
                st.rerun()
        with col_stop:
            if st.button("Stop", width="stretch"):
                post_json(api_base_url, f"/capture/{selected_camera}/stop", {})
                st.rerun()
        st.dataframe(capture_rows, width="stretch", hide_index=True, height=140)

        st.markdown("<div class='section-title'>Update Space</div>", unsafe_allow_html=True)
        with st.form("observation", border=False):
            slot_id = st.selectbox("Space", [state["slot_id"] for state in states])
            state_choice = st.segmented_control("State", ["Occupied", "Free", "Unknown"], default="Occupied")
            confidence = st.slider("Confidence", 0.0, 1.0, 0.92, 0.01)
            submitted = st.form_submit_button("Apply", width="stretch")
        if submitted:
            occupancy_score = 0.92 if state_choice == "Occupied" else 0.05
            quality_score = confidence if state_choice != "Unknown" else 0.1
            if state_choice == "Unknown":
                occupancy_score = 0.5
            camera_id = cameras[0]["id"] if cameras else "pklot-pucpr-camera"
            post_json(
                api_base_url,
                "/observations",
                {
                    "camera_id": camera_id,
                    "frame_id": "operator-dashboard",
                    "model_version": "operator-validation-v1",
                    "observations": [
                        {
                            "slot_id": slot_id,
                            "occupancy_score": occupancy_score,
                            "quality_score": quality_score,
                        }
                    ],
                },
            )
            st.rerun()

    st.divider()
    tab_spaces, tab_evidence, tab_cameras, tab_events, tab_assistant = st.tabs(
        ["Spaces", "Evidence", "Cameras", "Events", "Assistant"]
    )

    with tab_spaces:
        st.dataframe(state_rows(states), width="stretch", hide_index=True, height=420)

    with tab_evidence:
        reference_url = resolve_api_media_url(api_base_url, lot.get("reference_image_uri"))
        if reference_url:
            st.image(reference_url, width="stretch")
            st.caption("Current calibrated camera image from /lot/topdown.")

        overlays = latest_overlay_files()
        if overlays:
            with st.expander("Generated overlays", expanded=False):
                selected = st.selectbox("Overlay", overlays, format_func=lambda path: path.name)
                if selected.suffix.lower() in {".mp4", ".mov", ".avi"}:
                    st.video(str(selected))
                else:
                    st.image(str(selected), width="stretch")
        elif not reference_url:
            st.info("No annotated overlays have been generated yet.")

    with tab_cameras:
        camera_rows = []
        for camera in cameras:
            camera_health = fetch_json(api_base_url, f"/cameras/{camera['id']}/health")
            camera_rows.append(
                {
                    "Camera": camera["id"],
                    "Site": camera["site_id"],
                    "Status": camera_health["status"].title(),
                    "Unknown Rate": f"{camera_health['unknown_state_rate']:.1%}",
                    "Frame Rate": camera_health["frame_rate"],
                    "Reason": camera_health["reason"],
                }
            )
        st.dataframe(camera_rows, width="stretch", hide_index=True, height=280)

    with tab_events:
        st.dataframe(event_rows(events), width="stretch", hide_index=True, height=360)

    with tab_assistant:
        query = st.text_input(
            "Operations question",
            placeholder="Ask about occupied spaces, utilization, camera health, or recent events",
        )
        if st.button("Ask", width="content") and query:
            answer = post_json(api_base_url, "/assistant/query", {"query": query})
            st.markdown(f"**Answer**  \n{answer['answer']}")
            st.caption(f"Route: {answer['route']} | Sources: {', '.join(answer['sources'])}")


if __name__ == "__main__":
    main()
