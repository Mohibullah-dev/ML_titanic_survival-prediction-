import streamlit as st
import pandas as pd
import joblib

# model load
model = joblib.load("titanic_model.pkl")

st.title("Titanic Survival Prediction")

st.write("Passenger details enter karo")

# user inputs
Pclass = st.selectbox("Passenger Class", [1,2,3])

Sex = st.selectbox("Sex", ["male","female"])

Age = st.slider("Age",1,80,25)

Embarked = st.selectbox("Embarked",["S","C","Q"])

familysize = st.slider("Family Size",1,10,1)

IsAlone = st.selectbox("Is Alone",[0,1])

fareperperson = st.number_input("Fare Per Person",0.0,500.0,10.0)

Dack = st.selectbox("Deck",["A","B","C","D","E","F","G","U"])

title = st.selectbox("Title",["Mr","Mrs","Miss","Master","Dr"])


# prediction button
if st.button("Predict"):

    data = pd.DataFrame([{
        "Pclass":Pclass,
        "Sex":Sex,
        "Age":Age,
        "Embarked":Embarked,
        "familysize":familysize,
        "IsAlone":IsAlone,
        "fareperperson":fareperperson,
        "Dack":Dack,
        "title":title
    }])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("Passenger Survived")
    else:
        st.error("Passenger Did Not Survive")