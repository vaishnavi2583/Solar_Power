#!/usr/bin/env python
# coding: utf-8

# In[1]:


import streamlit as st
import numpy as np
import pickle


# In[2]:


# Load trained model and scaler
model = pickle.load(open("gbr.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


# In[3]:


# Page configuration
st.set_page_config(
    page_title="Solar Power Generation Prediction",
    layout="centered"
)


# In[5]:


st.title("Solar Power Generation Prediction System")
st.markdown("""
This application predicts **solar power generation** based on  
environmental and weather conditions.
""")
st.divider()


# In[12]:


##Input Section
distance_to_solar_noon = 0.5
temperature = 26.0
wind_direction = 180.0
wind_speed = 3.2
sky_cover = 1
visibility = 12.0
humidity = 60.0
average_wind_speed = 3.0
average_pressure = 29.8


# In[13]:


# Prediction button
if st.button("Predict Power Generation"):  
    input_data = np.array([[
        distance_to_solar_noon,
        temperature,
        wind_direction,
        wind_speed,
        sky_cover,
        visibility,
        humidity,
        average_wind_speed,
        average_pressure
    ]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    st.success(
        f"Predicted Solar Power Generated: **{prediction[0]:.2f} Joules**" )
st.divider()


# In[8]:


st.caption("Developed for Academic Model Deployment Project")


# In[ ]:




