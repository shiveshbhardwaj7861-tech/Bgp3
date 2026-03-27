
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Bhagalpuri Intelligence", layout="wide")

st.title("Bhagalpuri Data Intelligence Dashboard 🚀")

uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Encoding
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col].astype(str))

    X = df_encoded.drop("purchase_intent", axis=1)
    y = df_encoded["purchase_intent"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Classification
    st.header("📊 Classification Model")
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred, average='weighted'))
    st.write("Recall:", recall_score(y_test, y_pred, average='weighted'))
    st.write("F1 Score:", f1_score(y_test, y_pred, average='weighted'))

    # Feature Importance
    st.subheader("Feature Importance")
    importances = clf.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    st.bar_chart(feat_imp)

    # Clustering
    st.header("🧠 Customer Segmentation")
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X)
    df['cluster'] = clusters

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(X)

    fig = plt.figure()
    plt.scatter(reduced[:,0], reduced[:,1], c=clusters)
    st.pyplot(fig)

    # Regression
    st.header("💰 Spending Prediction")
    reg = RandomForestRegressor(random_state=42)
    reg.fit(X_train, y_train)
    st.write("Sample predictions:", reg.predict(X_test)[:5])

    # FIXED Association Rules
    st.header("🔗 Association Rules")

    cols = [
        "interest_saree",
        "interest_dupatta",
        "interest_kurta",
        "interest_lelan",
        "interest_home_decor",
        "interest_gift"
    ]

    df_bool = df[cols].copy()

    # Ensure binary
    df_bool = df_bool.applymap(lambda x: 1 if x > 0 else 0)

    freq_items = apriori(df_bool, min_support=0.1, use_colnames=True)
    rules = association_rules(freq_items, metric="lift", min_threshold=1)

    if not rules.empty:
        st.dataframe(rules[['antecedents','consequents','support','confidence','lift']])
    else:
        st.write("No strong association rules found.")
