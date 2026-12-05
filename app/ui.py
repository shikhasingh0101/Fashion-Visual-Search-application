
import streamlit as st
import requests
import os
from pathlib import Path

API = os.getenv("API_URL", "http://localhost:8000")
ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="THREADS | Visual Search",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f8f5f1 0%, #f4f0eb 100%);
}

[data-testid="stSidebar"] {
    background: #201c1a;
    color: #f8f3ed;
}

[data-testid="stSidebar"] * {
    color: #f8f3ed !important;
}

.hero {
    padding: 26px 32px;
    border-radius: 24px;
    background: #24201e;
    color: #f9f2e9;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 48px;
    letter-spacing: -1px;
    margin: 0;
}

.hero p {
    color: #d7c9bd;
    margin: 8px 0 0;
    font-size: 15px;
}

.eyebrow {
    letter-spacing: 3px;
    font-size: 11px;
    color: #c79e75;
    font-weight: 700;
}

.metric {
    background: white;
    border: 1px solid #e9e1d8;
    padding: 16px;
    border-radius: 16px;
}

.metric b {
    font-size: 25px;
    color: #27211e;
}

.metric span {
    display: block;
    color: #84766c;
    font-size: 12px;
    margin-top: 3px;
}

.product {
    background: white;
    border: 1px solid #e9e1d8;
    border-radius: 16px;
    padding: 12px;
    margin-bottom: 8px;
}

.product h4 {
    font-size: 14px;
    margin: 8px 0 2px;
    color: #302923;
}

.product small {
    color: #8b7b70;
}

.stButton > button {
    background: #27211e;
    color: #fff;
    border: 0;
    border-radius: 12px;
    padding: 10px 18px;
}

.stButton > button:hover {
    background: #9b7251;
    color: white;
    border: 0;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="eyebrow">THREADS / LAB</div>',
        unsafe_allow_html=True
    )

    st.title("Fashion Intelligence")

    page = st.radio(
        "WORKSPACE",
        ["Visual Search", "Feature Store", "Project Guide"],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("CV × Feature Engineering × MLOps")
    st.caption("Prototype • local-first • reproducible")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">AI-POWERED DISCOVERY</div>
    <h1>Find your next<br>favorite thing.</h1>
    <p>Search fashion by image, not just by words.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FEATURE STORE STATISTICS
# --------------------------------------------------

try:
    stats_response = requests.get(
        API + "/api/features/stats",
        timeout=3
    )
    stats_response.raise_for_status()
    stats = stats_response.json()

except requests.RequestException:
    stats = {
        "total_features": 0,
        "stale_features": 0,
        "freshness_sla_hours": 24,
        "model_versions": []
    }


# --------------------------------------------------
# VISUAL SEARCH PAGE
# --------------------------------------------------

if page == "Visual Search":

    m1, m2, m3 = st.columns(3)

    metric_values = (
        stats.get("total_features", 0),
        stats.get("stale_features", 0),
        "24h"
    )

    metric_labels = (
        "Indexed products",
        "Stale embeddings",
        "Freshness target"
    )

    for col, value, label in zip(
        (m1, m2, m3),
        metric_values,
        metric_labels
    ):
        col.markdown(
            f"""
            <div class="metric">
                <b>{value}</b>
                <span>{label}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    left, right = st.columns(
        [1, 1.6],
        gap="large"
    )

    # ----------------------------------------------
    # LEFT: IMAGE UPLOAD AND SEARCH CONTROLS
    # ----------------------------------------------

    with left:

        st.subheader("Search with a photo")

        uploaded = st.file_uploader(
            "Drop an outfit, product, or inspiration image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded:
            st.image(uploaded, width=280)

        category = st.selectbox(
            "Category filter",
            [
                "All categories",
                "Apparel",
                "Accessories",
                "Footwear",
                "Unknown"
            ]
        )

        k = st.slider(
            "Similar items",
            min_value=4,
            max_value=20,
            value=8
        )

        go = st.button(
            "✦  Find similar products",
            use_container_width=True
        )

        if go:

            if not uploaded:
                st.warning("Upload an image first.")

            elif stats.get("total_features", 0) == 0:
                st.info(
                    "Index the demo or dataset first. "
                    "See Project Guide."
                )

            else:

                with st.spinner(
                    "Comparing visual features..."
                ):

                    params = {"k": k}

                    cat = (
                        None
                        if category == "All categories"
                        else category
                    )

                    if cat:
                        params["category"] = cat

                    try:
                        response = requests.post(
                            API + "/api/search",
                            files={
                                "image": (
                                    uploaded.name,
                                    uploaded.getvalue(),
                                    uploaded.type
                                )
                            },
                            params=params,
                            timeout=60
                        )

                        response.raise_for_status()
                        result = response.json()

                    except requests.RequestException as error:
                        result = {"error": str(error)}

                    st.session_state["search_result"] = result


    # ----------------------------------------------
    # RIGHT: VISUAL SEARCH RESULTS
    # ----------------------------------------------

    with right:

        st.subheader("Your visual matches")

        result = st.session_state.get("search_result")

        if result and result.get("results"):

            st.caption(
                f"Embedding: {result.get('embedding_ms', 0)} ms "
                f"· Online lookup: {result.get('lookup_ms', 0)} ms"
            )

            # Explicitly sort highest similarity first.
            ranked_results = sorted(
                result["results"],
                key=lambda item: float(item.get("score", 0)),
                reverse=True
            )

            for i, item in enumerate(ranked_results):

                with st.container():

                    col1, col2 = st.columns([1, 3])

                    # Product image
                    with col1:

                        path = Path(
                            item.get("image_path", "")
                        )

                        if not path.is_absolute():
                            path = ROOT / path

                        if path.exists():
                            st.image(
                                str(path),
                                use_container_width=True
                            )
                        else:
                            st.caption("Image unavailable")

                    # Product information
                    with col2:

                        st.markdown(
                            f"**#{i + 1} — {item.get('title', 'Untitled')[:50]}**"
                        )

                        st.caption(
                            f"{item.get('category', 'Fashion')} · "
                            f"Similarity: {float(item.get('score', 0)):.3f}"
                        )

                        if item.get("stale"):
                            st.warning("Embedding stale")

                    st.divider()

        elif result and result.get("error"):

            st.error(result["error"])

        else:

            st.markdown(
                """
                <div class="product">
                    Upload a reference image to reveal visually
                    similar pieces from the indexed catalog.
                </div>
                """,
                unsafe_allow_html=True
            )


# --------------------------------------------------
# FEATURE STORE PAGE
# --------------------------------------------------

elif page == "Feature Store":

    st.subheader("Feature health & lineage")

    st.json(stats)

    st.markdown("**Feature contract**")

    model_versions = stats.get("model_versions", [])

    model_version = (
        model_versions[0]
        if model_versions
        else "—"
    )

    st.table([
        {
            "Feature": "image_embedding",
            "dtype": "float32 vector",
            "entity": "product_id",
            "freshness SLA": "24 hours",
            "version": model_version
        },
        {
            "Feature": "category",
            "dtype": "string",
            "entity": "product_id",
            "freshness SLA": "On catalog update",
            "version": "catalog-v1"
        }
    ])

    st.info(
        "Offline and online vectors must share preprocessing, "
        "model checkpoint, pooling strategy, normalization, "
        "dimension, and feature/model version."
    )


# --------------------------------------------------
# PROJECT GUIDE PAGE
# --------------------------------------------------

elif page == "Project Guide":

    st.subheader("Run the prototype")

    st.markdown(
        """
        1. Install requirements.
        2. Build demo index or ingest Fashion Product Images.
        3. Start FastAPI.
        4. Start Streamlit.
        """
    )

    st.code(
        "python scripts/create_demo_catalog.py\n"
        "python -m src.pipeline --csv data/raw/styles.csv "
        "--images data/raw/images --backend vit\n"
        "uvicorn src.api:app --reload\n"
        "streamlit run app/ui.py"
    )

    st.markdown(
        "Dataset guide and architecture are documented in "
        "`README.md` and `reports/integrated_report.md`."
    )
