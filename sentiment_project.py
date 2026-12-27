import streamlit as st
import joblib
import re
import pandas as pd 
import numpy as np
def mycleaning(doc):
    return re.sub("[^a-zA-Z ]","",doc).lower()

model=joblib.load("sentiment_model.pkl")
import base64

def get_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

img = get_base64("hai g.jpg")

st.markdown(f"""
<div style="
    background-image: linear-gradient(rgba(0,0,0,0.35), rgba(0,0,0,0.35)),
                      url('data:image/jpeg;base64,{img}');
    background-size: cover;
    background-position: center;
    border-radius: 10px;
    padding: 70px 20px;
    text-align: center;
    color: white;">
    <h1 style="color:white;">Give your reviw here bitch!!</h1>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Here, you need this..")
st.sidebar.image("cat.jpg")
st.sidebar.image("monkey.jpg")


st.sidebar. title("About Project")
st.sidebar.write("Baba ki kripa se kuch banaya ha dekh lo.")

st.sidebar. title("Locate us at")
st.sidebar.write("पिचे वाली गली आगे वाली रोड ऊपर वाली मंजिल निचे वाला मकान।") 

st.sidebar.title("About")
st.sidebar.write("baba secular ka BADA wala bhgat")
st.sidebar.image("baba.jpg")


sample=st.text_input("enter review")
if st.button("Predict"):
    pred=model.predict([sample])
    prob=model.predict_proba([sample])
    if pred[0] == 0:
        st.write("Neg 👎🏿")
        st.write(f"Confidence Score : {prob[0][0] :.2f}")
    else:
        st.write("Pos 👍")
        st.write(f"Confidence Score : {prob[0][1] :.2f}")
        st.balloons()

st.write("#### Bulk Prediction")
file=st.file_uploader("select file",type=["csv","txt"])
if file:
    df=pd.read_csv(file,names=["Review"])
    placeholder=st.empty()
    placeholder.dataframe(df)
    if st.button("Predict",key="b2"):
        corpus=df.Review
        pred=model.predict(corpus)
        prob=np.max(model.predict_proba(corpus),axis=1)
        df['Sentiemnt' ]=pred
        df['Confidance' ]=prob
        df['Sentiemnt' ]=df['Sentiemnt' ].map({0:'neg',1:'pos'})
        placeholder.dataframe(df)
