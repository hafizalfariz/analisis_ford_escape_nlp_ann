import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

def run():
    # Logo dan Judul
    st.markdown('<h1 style="text-align: center;">Ford Escape Complaints EDA</h1>', unsafe_allow_html=True)
    st.markdown("<h4 style='text-align: center;'>Exploratory Data Analysis of Ford Escape Customer Complaints</h4>", unsafe_allow_html=True)
    st.markdown('<hr>', unsafe_allow_html=True)
    logo = Image.open('./src/logo.jpg')
    st.image(logo, caption=None, use_container_width=True)
    st.markdown("<div style='text-align:center;'><em>By Hafiz Alfariz</em></div>", unsafe_allow_html=True)
    st.markdown('<hr>', unsafe_allow_html=True)

    # Load Data
    df = pd.read_csv('./src/ford_escape_complaints_clean.csv')

    # Show Data Sample
    st.subheader('Ford Escape Complaints Data Sample')
    st.dataframe(df.head(10))

    # Component Distribution
    st.subheader('Component Distribution')
    comp_counts = df['components'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=comp_counts.index, y=comp_counts.values, ax=ax, palette='viridis')
    ax.set_title('Complaint Component Distribution')
    ax.set_ylabel('Number of Complaints')
    ax.set_xlabel('Component')
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Model Year Distribution
    st.subheader('Model Year Distribution')
    st.write(df['modelYear'].value_counts().sort_index())
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(x='modelYear', data=df, order=sorted(df['modelYear'].dropna().unique()), ax=ax, palette='crest')
    ax.set_title('Ford Escape Model Year Distribution')
    ax.set_xlabel('Model Year')
    ax.set_ylabel('Number of Complaints')
    plt.tight_layout()
    st.pyplot(fig)

    # Complaint Length Distribution
    st.subheader('Complaint Text Length Distribution')
    df['summary_length'] = df['summary'].apply(lambda x: len(str(x).split()))
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['summary_length'], bins=30, kde=True, color=None, ax=ax, palette='mako')
    ax.set_title('Complaint Text Length Distribution')
    ax.set_xlabel('Number of Words')
    st.pyplot(fig)

    # Wordcloud
    st.subheader('Wordcloud of Complaint Summaries')
    from wordcloud import WordCloud, STOPWORDS
    text = ' '.join(df['summary'].dropna().astype(str))
    stopwords_wc = set(STOPWORDS)
    wc = WordCloud(width=900, height=400, background_color='white', stopwords=stopwords_wc, colormap='plasma').generate(text)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)



    # Complaints per Product Year
    st.subheader('Complaints per Product Year')
    def extract_product_year(x):
        try:
            import json
            items = json.loads(x.replace("'", '"'))
            return items[0]['productYear'] if items and 'productYear' in items[0] else None
        except Exception:
            return None

    prod_year = df['products'].apply(extract_product_year)
    prod_year_counts = pd.Series(prod_year).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=prod_year_counts.index.astype(str), y=prod_year_counts.values, ax=ax, palette='flare')
    ax.set_title('Complaints per Product Year')
    ax.set_ylabel('Number of Complaints')
    ax.set_xlabel('Product Year')
    st.pyplot(fig)

    st.markdown('<hr>', unsafe_allow_html=True)

if __name__ == "__main__":
    run()