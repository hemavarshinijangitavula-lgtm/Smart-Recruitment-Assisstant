# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
import plotly.express as px

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Smart Recruitment Assistant",
    page_icon="🤖",
    layout="wide"
)

# -------------------------------------------------
# Title
# -------------------------------------------------

st.title("🤖 Smart Recruitment Assistant")

st.write("""
AI-powered application that helps organizations evaluate,
predict, rank, and categorize job applicants.
""")

# -------------------------------------------------
# Features
# -------------------------------------------------

st.markdown("---")

st.header("🚀 Features")

col1, col2 = st.columns(2)

with col1:

    st.success("✅ Hiring Score Calculation")

    st.success(
        "✅ Candidate Selection Prediction using Machine Learning"
    )

    st.success("✅ Candidate Ranking")

with col2:

    st.success(
        "✅ Candidate Clustering "
        "(Excellent, Strong, Average, Needs Improvement)"
    )

    st.success("✅ Interactive Dashboard with Charts")

    st.success(
        "✅ Runs completely in VS Code using Streamlit"
    )

st.markdown("---")

# -------------------------------------------------
# Sidebar Inputs
# -------------------------------------------------

st.sidebar.header("📝 Candidate Details")

education = st.sidebar.selectbox(
    "Education",
    ["B.Tech", "M.Tech", "MBA", "B.Sc", "MCA"]
)

skills = st.sidebar.slider(
    "Technical Skills Score",
    0, 100, 70
)

aptitude = st.sidebar.slider(
    "Aptitude Score",
    0, 100, 75
)

communication = st.sidebar.slider(
    "Communication Score",
    0, 100, 80
)

certifications = st.sidebar.slider(
    "Certifications",
    0, 10, 3
)

internships = st.sidebar.slider(
    "Internships",
    0, 5, 1
)

projects = st.sidebar.slider(
    "Projects Completed",
    0, 10, 4
)

experience = st.sidebar.slider(
    "Experience (Years)",
    0, 15, 2
)

interview = st.sidebar.slider(
    "Interview Score",
    0, 100, 78
)

# -------------------------------------------------
# Education Encoding
# -------------------------------------------------

edu_map = {
    "B.Tech": 4,
    "M.Tech": 5,
    "MBA": 4,
    "B.Sc": 2,
    "MCA": 3
}

edu_score = edu_map[education]

# -------------------------------------------------
# Hiring Score Calculation
# -------------------------------------------------

hiring_score = (

    skills * 0.20 +

    aptitude * 0.15 +

    communication * 0.15 +

    certifications * 3 +

    internships * 4 +

    projects * 2 +

    experience * 5 +

    interview * 0.25 +

    edu_score * 2

)

hiring_score = round(hiring_score, 2)

st.header("📊 Hiring Score")

st.metric(
    "Candidate Hiring Score",
    hiring_score
)

# -------------------------------------------------
# Dummy Dataset
# -------------------------------------------------

np.random.seed(42)

data = pd.DataFrame({

    "score":
    np.random.randint(40, 120, 100),

    "selected":
    np.random.randint(0, 2, 100)

})

# -------------------------------------------------
# Machine Learning Prediction
# -------------------------------------------------

X = data[["score"]]

y = data["selected"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

prediction = model.predict(
    [[hiring_score]]
)

st.header("🎯 Selection Prediction")

if prediction[0] == 1:

    st.success(
        "✅ Candidate is likely to be SELECTED"
    )

else:

    st.error(
        "❌ Candidate is likely to be REJECTED"
    )

# -------------------------------------------------
# Candidate Clustering
# -------------------------------------------------

cluster_data = np.array(
    data["score"]
).reshape(-1, 1)

kmeans = KMeans(

    n_clusters=4,

    random_state=42,

    n_init=10

)

kmeans.fit(cluster_data)

centers = sorted(
    kmeans.cluster_centers_.flatten()
)

if hiring_score >= centers[3]:

    category = "🏆 Excellent"

elif hiring_score >= centers[2]:

    category = "⭐ Strong"

elif hiring_score >= centers[1]:

    category = "👍 Average"

else:

    category = "📈 Needs Improvement"

st.header("📌 Candidate Category")

st.info(category)

# -------------------------------------------------
# Candidate Ranking
# -------------------------------------------------

st.header("🏅 Candidate Ranking")

ranking = pd.DataFrame({

    "Candidate": [

        "Aman",

        "Rahul",

        "Priya",

        "Sneha",

        "Arjun"

    ],

    "Hiring Score": [

        95,

        89,

        85,

        80,

        76

    ]

})

# Add Current Candidate

new_candidate = pd.DataFrame({

    "Candidate": ["You"],

    "Hiring Score": [hiring_score]

})

ranking = pd.concat(

    [ranking, new_candidate],

    ignore_index=True

)

ranking = ranking.sort_values(

    by="Hiring Score",

    ascending=False

)

ranking.index += 1

st.dataframe(

    ranking,

    use_container_width=True

)

# -------------------------------------------------
# Interactive Dashboard
# -------------------------------------------------

st.header("📈 Interactive Dashboard")

col1, col2 = st.columns(2)

# Histogram

with col1:

    fig1 = px.histogram(

        data,

        x="score",

        nbins=20,

        title="Candidate Score Distribution"

    )

    st.plotly_chart(

        fig1,

        use_container_width=True

    )

# Pie Chart

with col2:

    selected_count = data["selected"].value_counts()

    pie_df = pd.DataFrame({

        "Status":

        ["Rejected", "Selected"],

        "Count":

        [

            selected_count.get(0, 0),

            selected_count.get(1, 0)

        ]

    })

    fig2 = px.pie(

        pie_df,

        names="Status",

        values="Count",

        title="Selected vs Rejected Candidates"

    )

    st.plotly_chart(

        fig2,

        use_container_width=True

    )

# -------------------------------------------------
# Bar Chart for Ranking
# -------------------------------------------------

st.subheader("📊 Top Candidates")

fig3 = px.bar(

    ranking,

    x="Candidate",

    y="Hiring Score",

    title="Candidate Ranking"

)

st.plotly_chart(

    fig3,

    use_container_width=True

)

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.success(

    "🚀 Smart Recruitment Assistant is running successfully in VS Code using Streamlit!"

)