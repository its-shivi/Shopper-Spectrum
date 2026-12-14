import pickle
import streamlit as st

# Set page title and layout
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# Clean modern retail analytics styling
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2rem;
            font-weight: 700;
            color: #0F766E;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            color: #475569;
            margin-bottom: 1.5rem;
        }
        .result-card {
            background-color: #F8FAFC;
            border-left: 5px solid #0F766E;
            padding: 1rem 1.2rem;
            border-radius: 6px;
            margin-top: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_artifacts():
    """Load saved clustering and recommendation files once."""
    with open("rfm_kmeans_model.pkl", "rb") as f:
        kmeans_model = pickle.load(f)

    with open("rfm_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("segment_map.pkl", "rb") as f:
        segment_map = pickle.load(f)

    with open("item_similarity_df.pkl", "rb") as f:
        similarity_df = pickle.load(f)

    return kmeans_model, scaler, segment_map, similarity_df


def get_top_recommendations(product_name, similarity_df, top_n=5):
    """Return top N most similar products based on cosine similarity."""
    cleaned_name = product_name.strip().upper()
    if cleaned_name not in similarity_df.columns:
        return []

    # Sort similarity scores from highest to lowest and skip the chosen product itself
    scores = similarity_df[cleaned_name].sort_values(ascending=False)
    recommendations = scores.iloc[1 : top_n + 1].index.tolist()
    return recommendations


# Header
st.markdown('<div class="main-title">🛒 Shopper Spectrum</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Customer Segmentation &amp; Product Recommendation Dashboard</div>',
    unsafe_allow_html=True
)

# Load saved artifacts safely
try:
    kmeans_model, scaler, segment_map, similarity_df = load_artifacts()
except FileNotFoundError as err:
    st.error(f"Missing model/data file: {err}. Please make sure all .pkl files are in the same folder as app.py.")
    st.stop()

# Two main tabs for the two required features
tab1, tab2 = st.tabs(["🎯 Product Recommendations", "👥 Customer Segmentation"])

# ---------------------------------------------------------
# Module 1: Product Recommendation
# ---------------------------------------------------------
with tab1:
    st.subheader("Find 5 Similar Products")
    st.write("Choose a product from the list or type a product name to see similar items.")

    product_list = sorted(list(similarity_df.columns))

    # Let the user either pick from known products or type a custom name
    selected_dropdown = st.selectbox("Select a product (optional helper):", [""] + product_list)
    typed_product = st.text_input("Or enter Product Name:", value=selected_dropdown)

    if st.button("Get Recommendations", type="primary"):
        if not typed_product.strip():
            st.warning("Please enter or select a product name first.")
        else:
            recs = get_top_recommendations(typed_product, similarity_df, top_n=5)
            if not recs:
                st.info("Product not found. Try picking an item from the dropdown list above.")
            else:
                st.success(f"Top 5 similar products for **{typed_product.strip().upper()}**:")
                for rank, item in enumerate(recs, start=1):
                    st.markdown(
                        f'<div class="result-card"><strong>{rank}. {item}</strong></div>',
                        unsafe_allow_html=True
                    )

# ---------------------------------------------------------
# Module 2: Customer Segmentation
# ---------------------------------------------------------
with tab2:
    st.subheader("Predict Customer Segment")
    st.write("Enter a customer's RFM values to predict which segment they belong to.")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=2000, value=30, step=1)
    with col2:
        frequency = st.number_input("Frequency (number of purchases)", min_value=1, max_value=1000, value=5, step=1)
    with col3:
        monetary = st.number_input("Monetary (total spend)", min_value=0.0, max_value=1000000.0, value=500.0, step=10.0)

    if st.button("Predict Cluster", type="primary"):
        # Scale inputs using the same scaler used during training
        input_scaled = scaler.transform([[recency, frequency, monetary]])
        cluster_id = int(kmeans_model.predict(input_scaled)[0])
        segment_label = segment_map.get(cluster_id, f"Cluster {cluster_id}")

        # Simple business action tip per segment
        segment_tips = {
            "High-Value": "Reward with VIP perks, early access to new items, and loyalty offers.",
            "Regular": "Encourage repeat orders with helpful bundles and seasonal reminders.",
            "Occasional": "Send targeted recommendations on popular or affordable items to build habit.",
            "At-Risk": "Run a win-back offer or reminder campaign before they churn completely."
        }
        tip = segment_tips.get(segment_label, "Use targeted campaigns suited to this customer group.")

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Predicted Segment: {segment_label}</h3>
                <p><strong>Cluster ID:</strong> {cluster_id}</p>
                <p><strong>Suggested Action:</strong> {tip}</p>
            </div>
            """,
            unsafe_allow_html=True
        )