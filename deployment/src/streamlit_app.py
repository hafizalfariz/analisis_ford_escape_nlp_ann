import streamlit as st
import eda
import prediction

# Page configuration
st.set_page_config(
    page_title='Ford Escape Complaints Dashboard',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Sidebar navigation
st.sidebar.title("Ford Escape Dashboard Navigation")
page = st.sidebar.selectbox(
    'Select Page:',
    ('Complaints EDA', 'Component Prediction')
)

# Run selected page
if page == 'Complaints EDA':
    eda.run()
elif page == 'Component Prediction':
    prediction.main()
