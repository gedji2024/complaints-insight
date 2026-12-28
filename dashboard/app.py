"""Dashboard on the committed result files: counts and scores only, no complaint text.

Run with: make dashboard
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, GREY = "#1F5F8B", "#D9742B", "#A9B4BC"
MODEL_NAMES = {"tfidf_svm": "TF-IDF + linear SVM", "embeddings_logreg": "Sentence embeddings + logistic regression",
               "tfidf_nb": "TF-IDF + Naive Bayes", "llm_zero_shot": "Small LLM, no training",
               "majority": "Always the most common issue"}


@st.cache_data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    test = json.loads((RESULTS / "test_classification.json").read_text())
    return (pd.read_csv(RESULTS / "dashboard_counts.csv"), pd.read_csv(RESULTS / "emerging_topics.csv"),
            pd.read_csv(RESULTS / "dashboard_topics.csv"), test)


def style(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      font=dict(size=14, color="#1B2A35"), legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#E4E9ED", automargin=True, rangemode="tozero")
    return fig


st.set_page_config(page_title="Complaints insight", layout="wide")
counts, tests, topics, scores = load()

st.title("What do bank account and credit card complaints talk about?")
st.markdown(f"{counts.n.sum():,} unique public complaints sent to the US CFPB, October 2024 to July 2026. "
            "Personal project (built with AI assistance).")
st.warning("Read with care: these complaints are not a representative sample of customers. People choose to "
           "complain and to publish their text, and news or online campaigns can change volumes. "
           "A larger share of complaints does not prove that a problem is more frequent among customers.")

left, middle, right = st.columns(3)
for column, (title, body) in zip((left, middle, right), json.loads((RESULTS / "findings.json").read_text())):
    column.subheader(title)
    column.markdown(body)

st.divider()
st.header("Follow a topic over time")
a, b = st.columns([1, 2])
product = a.selectbox("Product", ["Both products", *sorted(counts["product"].unique())])
order = tests.sort_values("q").topic.drop_duplicates().tolist()
topic = b.selectbox("Topic (ordered by the test of unusual rises)", order)

view = counts if product == "Both products" else counts[counts["product"] == product]
total = view.groupby("month").n.sum()
in_topic = view[view.topic_name == topic].groupby("month").n.sum().reindex(total.index, fill_value=0)
share = 100 * in_topic / total

c1, c2 = st.columns(2)
c1.markdown("**Share of complaints about this topic (%)**")
fig = go.Figure(go.Scatter(x=share.index, y=share, mode="lines+markers", line=dict(color=BLUE, width=3), name="Share"))
flagged = tests[(tests.topic == topic) & tests.emerging].month
if product == "Both products" and len(flagged):
    fig.add_scatter(x=flagged, y=share[flagged], mode="markers", name="Unusual rise (corrected test)",
                    marker=dict(color=ORANGE, size=14, symbol="diamond"))
c1.plotly_chart(style(fig), width="stretch")
c2.markdown("**Number of complaints about this topic**")
c2.plotly_chart(style(go.Figure(go.Bar(x=in_topic.index, y=in_topic, marker_color=GREY))), width="stretch")
st.markdown(f"{int(tests.emerging.sum())} of {len(tests)} topic-months pass the test. "
           "Orange diamonds would mark an unusual rise: share at least 1.25 times the previous 6 months, with a false discovery rate of 5% over "
           "all topics and months. Tested from April 2025. Shown for both products together. July 2026 is incomplete and is not tested.")

st.divider()
c3, c4 = st.columns(2)
c3.header("Which issues does a topic contain?")
issues = view[view.topic_name == topic].groupby("label").n.sum().sort_values().tail(6)
c3.markdown("Issue chosen by the consumer on the form, number of complaints")
c3.plotly_chart(style(go.Figure(go.Bar(x=issues, y=issues.index.str.wrap(38).str.replace("\n", "<br>"), orientation="h",
                                       marker_color=BLUE, text=issues.map("{:,}".format), textposition="auto"))), width="stretch")
c4.header("Can a model find the issue?")
sub = scores["llm_subsample"]["models"]
rows = sorted(((MODEL_NAMES[m], v["macro_f1"]) for m, v in sub.items()), key=lambda r: r[1]["value"])
values = [r[1]["value"] for r in rows]
c4.markdown(f"Macro-F1 on the same {scores['llm_subsample']['n']} test complaints, with 95% intervals")
c4.plotly_chart(style(go.Figure(go.Bar(
    x=values, y=[pd.Series([r[0]]).str.wrap(26).str.replace("\n", "<br>")[0] for r in rows], orientation="h",
    marker_color=[BLUE if v == max(values) else GREY for v in values],
    error_x=dict(array=[r[1]["ci95"][1] - r[1]["value"] for r in rows],
                 arrayminus=[r[1]["value"] - r[1]["ci95"][0] for r in rows], color="#1B2A35")))), width="stretch")

st.divider()
st.header("All topics")
st.dataframe(topics.sort_values("n", ascending=False).rename(columns={
    "topic_name": "Topic", "n": "Complaints", "share_with_amount": "With an amount",
    "median_largest_amount": "Median largest amount ($)", "mentions_phone": "Phone", "mentions_branch": "Branch",
    "mentions_online": "Online/app", "mentions_email": "Email", "mentions_letter": "Letter", "mentions_chat": "Chat"}),
    hide_index=True, width="stretch",
    column_config={c: st.column_config.NumberColumn(format="percent") for c in
                   ("With an amount", "Phone", "Branch", "Online/app", "Email", "Letter", "Chat")}
    | {"Median largest amount ($)": st.column_config.NumberColumn(format="$%d")})
st.markdown("Topics come from a topic model; their names were written by an AI assistant from the top words. Channel columns "
           "show the share of complaints where keyword rules find a mention of the channel. Source: CFPB Consumer Complaint "
           "Database Narratives Archive (public domain).")
