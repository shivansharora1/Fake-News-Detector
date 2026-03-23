# import streamlit as st
# import joblib
# from utils import clean_text

# model = joblib.load("models/model.pkl")

# st.set_page_config(page_title="Fake News Detector", page_icon="📰")
# st.title("📰 Fake News Detection App")
# st.write("Enter a news text below to check if it's **Real or Fake**")

# news_text = st.text_area("✍️ Enter News Content Here:")

# if st.button("Analyze"):
#     if news_text.strip() == "":
#         st.warning("Please enter some text.")
#     else:
#         clean_input = clean_text(news_text)
#         prediction = model.predict([clean_input])[0]
#         probability = model.predict_proba([clean_input])[0][1]

#         if prediction == 1:
#             st.error("🚨 Fake News Detected!")
#             st.write(f"Fake Probability: **{probability:.2f}**")
#         else:
#             st.success("✅ News Seems Real")
#             st.write(f"Fake Probability: **{probability:.2f}**")
import streamlit as st
import pandas as pd
import altair as alt
import joblib

# -----------------------
# Page configuration
# -----------------------
st.set_page_config(layout="wide")
col1, col2 = st.columns(2)

# -----------------------
# Left Column: Inputs
# -----------------------
with col1:
    st.header("News Input")
    title_input = st.text_input("News Title")
    content_input = st.text_area("News Content")

    uploaded_file = st.file_uploader(
        "Upload news data file (.csv or .txt)",
        type=["csv", "txt"]
    )

    data_df = pd.DataFrame()
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                data_df = pd.read_csv(uploaded_file)
            else:
                text_data = uploaded_file.getvalue().decode("utf-8").splitlines()
                data_df = pd.DataFrame(text_data, columns=["content"])
        except Exception as e:
            st.error(f"Error reading file: {e}")
            data_df = pd.DataFrame()

# -----------------------
# Load ML model
# -----------------------
model = joblib.load("models/model.pkl")

# -----------------------
# Prediction Function
# -----------------------
def show_prediction(text):
    if not text:
        return

    proba = model.predict_proba([text])[0][1]  # Fake-news probability

    # Custom threshold
    if proba > 0.40:
        label_str = "Likely Fake"
    if proba > 0.30:
        label_str = "Might be Fake"
    else:
        label_str = "Likely Real"

    st.subheader(f"Prediction: {label_str}")
    st.write(f"*Fake news probability*: {proba:.2%}")

    st.progress(proba)

    df_pie = pd.DataFrame({
        "Category": ["Fake", "Real"],
        "Probability": [proba, 1-proba]
    })

    pie_chart = alt.Chart(df_pie).mark_arc().encode(
        theta=alt.Theta(field="Probability", type="quantitative"),
        color=alt.Color(
            field="Category",
            type="nominal",
            scale=alt.Scale(domain=["Fake", "Real"], range=["red", "lightgreen"])
        )
    )
    st.altair_chart(pie_chart, use_container_width=True)

# -----------------------
# Right Column: Output
# -----------------------
with col2:
    st.header("Prediction Output")

    combined_text = f"{title_input} {content_input}".strip()
    if combined_text:
        show_prediction(combined_text)

    if uploaded_file is not None and not data_df.empty:
        for idx, row in data_df.iterrows():
            parts = []
            if "title" in row.index:
                parts.append(str(row["title"]))
            if "content" in row.index:
                parts.append(str(row["content"]))
            text = " ".join(parts).strip()

            if not text:
                text = str(row.iloc[0])

            if text:
                st.markdown(f"**Article {idx+1}:**")
                show_prediction(text)
