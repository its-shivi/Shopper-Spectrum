## Note on `item_similarity_df.pkl`

The precomputed item-to-item cosine similarity matrix (`item_similarity_df.pkl`, ~114 MB) is omitted from this repository because it exceeds GitHub's 100 MB single-file limit.

### How to Generate & Run Locally
1. Run the data cleaning and collaborative filtering cells in `Online_Retail_EDA_Submission.ipynb` to generate `item_similarity_df.pkl`.
2. Place `item_similarity_df.pkl` in the same directory as `app.py`, `rfm_kmeans_model.pkl`, `rfm_scaler.pkl`, and `segment_map.pkl`.
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
