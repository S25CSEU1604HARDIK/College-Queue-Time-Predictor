from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from generate_data import SERVICES,DAYS,FEATURES,TARGET
from train_model import train
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Campus Queue Predictor',page_icon='🎓',layout='wide')
st.markdown('''<style>.stApp {background:linear-gradient(130deg,#0e172a,#172554);color:#eef2ff} [data-testid="stMetric"] {background:#243653;padding:18px;border-radius:14px} h1,h2,h3,p,label {color:#eef2ff!important}</style>''',unsafe_allow_html=True)
@st.cache_resource
def load_model():
    path=ROOT/'queue_model.joblib'
    return joblib.load(path) if path.exists() else train()
bundle=load_model()
st.title('🎓 Campus Queue Time Predictor')
st.caption('Smart campus • Machine learning • Plan your visit')
st.warning('Demo trained on synthetic data unless you replace queue_data.csv with real observations and retrain. Predictions are estimates, not live queue measurements.')
a,b,c=st.tabs(['Predict waiting time','Model performance','Collect real data'])
with a:
    with st.form('predict'):
        left,right=st.columns(2)
        with left:
            service=st.selectbox('Service location',SERVICES)
            day=st.selectbox('Day',DAYS)
            hour=st.slider('Hour (24-hour format)',8,18,13)
        with right:
            students=st.number_input('Students ahead of you',0,60,12)
            counters=st.number_input('Active counters',1,5,2)
            service_minutes=st.number_input('Average service time per student (minutes)',1.0,10.0,3.0,0.5)
        submit=st.form_submit_button('Predict waiting time',type='primary')
    if submit:
        row=dict(zip(FEATURES,[service,day,hour,students,counters,service_minutes]))
        wait=max(0,float(bundle['model'].predict(pd.DataFrame([row]))[0]))
        if students==0: wait=0
        x,y,z=st.columns(3)
        x.metric('Estimated wait',f'{wait:.1f} min'); y.metric('Queue status','Low' if wait<10 else 'Moderate' if wait<25 else 'High'); z.metric('Selected model',bundle['name'])
        st.success('Good time to visit.' if wait<10 else 'Allow extra time or consider visiting later.')
        scenarios=pd.DataFrame([{**row,'counters':i} for i in range(1,6)])
        scenarios['Predicted minutes']=bundle['model'].predict(scenarios[FEATURES]).clip(min=0) if students else 0
        st.plotly_chart(px.bar(scenarios,x='counters',y='Predicted minutes',title='Estimated wait by number of counters',template='plotly_dark'),use_container_width=True)
with b:
    st.subheader('Validation performance — lower MAE is better')
    st.dataframe(bundle['metrics'],hide_index=True)
    st.plotly_chart(px.bar(bundle['metrics'],x='Model',y='MAE',color='Model',template='plotly_dark'),use_container_width=True)
    st.write('Selected model:',bundle['name']); st.write('Independent test results:',bundle['test'])
    st.caption('MAE and RMSE are measured in minutes. R² measures explained variation. Synthetic-data scores do not establish real-world accuracy.')
with c:
    st.subheader('Record an actual queue observation')
    with st.form('collect',clear_on_submit=True):
        s=st.selectbox('Observed location',SERVICES); d=st.selectbox('Observed day',DAYS); h=st.slider('Observed hour',8,18,13)
        n=st.number_input('Students ahead at arrival',0,60,10); k=st.number_input('Counters operating',1,5,2); m=st.number_input('Average service minutes',1.0,10.0,3.0); w=st.number_input('Actual wait until service starts (minutes)',0.0,600.0,10.0)
        save=st.form_submit_button('Save observation')
    path=ROOT/'real_observations.csv'
    if save:
        pd.DataFrame([dict(zip(FEATURES+[TARGET],[s,d,h,n,k,m,w]))]).to_csv(path,mode='a',header=not path.exists(),index=False)
        st.success('Observation saved locally.')
    if path.exists():
        st.download_button('Download collected observations',path.read_bytes(),'real_observations.csv','text/csv')
        st.dataframe(pd.read_csv(path).tail(10))
