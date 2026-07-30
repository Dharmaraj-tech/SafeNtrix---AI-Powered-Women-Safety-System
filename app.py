import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
import os
from datetime import datetime

import plotly.graph_objects as go

import folium
from streamlit_folium import st_folium


# --------------------------------------------
# PAGE CONFIG
# --------------------------------------------

st.set_page_config(
    page_title="SafeNtrix",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------
# CUSTOM CSS
# --------------------------------------------

st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

.main{
background:#f4f8fc;
}

.big-title{
font-size:42px;
font-weight:bold;
color:#1565C0;
}

.sub-title{
font-size:18px;
color:gray;
margin-bottom:20px;
}

.card{

background:white;

padding:20px;

border-radius:15px;

box-shadow:0px 2px 15px rgba(0,0,0,.08);

margin-bottom:15px;

}

.status{

background:#1565C0;

color:white;

padding:10px;

border-radius:10px;

text-align:center;

font-weight:bold;

font-size:18px;

}

.safe{

background:#2E7D32;

color:white;

padding:12px;

border-radius:10px;

text-align:center;

font-size:22px;

font-weight:bold;

}

.danger{

background:#C62828;

color:white;

padding:12px;

border-radius:10px;

text-align:center;

font-size:22px;

font-weight:bold;

}

</style>

""",unsafe_allow_html=True)

# --------------------------------------------
# HEADER
# --------------------------------------------

st.markdown(
'<div class="big-title">🛡 SafeNtrix</div>',
unsafe_allow_html=True
)

st.markdown(
'<div class="sub-title">AI Powered Women Safety Monitoring System</div>',
unsafe_allow_html=True
)

st.divider()

# --------------------------------------------
# LOAD ML MODELS
# --------------------------------------------

activity_model=None
emotion_model=None
keyword_model=None

try:
    activity_model=joblib.load("activity_model.pkl")
except:
    pass

try:
    emotion_model=joblib.load("emotion_model.pkl")
except:
    pass

try:
    keyword_model=joblib.load("keyword_model.pkl")
except:
    pass

# --------------------------------------------
# SIDEBAR
# --------------------------------------------

st.sidebar.title("👩 User Profile")

name=st.sidebar.text_input(
"Name",
"Shree Varsha"
)

phone=st.sidebar.text_input(
"Phone",
"+91 9876543210"
)

guardian=st.sidebar.text_input(
"Emergency Contact",
"+91 9876500000"
)

blood=st.sidebar.selectbox(

"Blood Group",

[
"A+",
"A-",
"B+",
"B-",
"AB+",
"AB-",
"O+",
"O-"
]

)

monitor=st.sidebar.toggle(
"Monitoring",
True
)

st.sidebar.divider()

st.sidebar.success("AI System Ready")

# --------------------------------------------
# DASHBOARD CARDS
# --------------------------------------------

battery=random.randint(65,100)

gps=random.choice([
"Connected",
"Connected",
"Connected",
"Weak Signal"
])

internet=random.choice([
"Online",
"Online",
"Offline"
])

temperature=round(
random.uniform(
25,
38
),
1
)

c1,c2,c3,c4=st.columns(4)

with c1:

    st.metric(

    "🔋 Battery",

    f"{battery}%"

    )

with c2:

    st.metric(

    "📍 GPS",

    gps

    )

with c3:

    st.metric(

    "🌐 Network",

    internet

    )

with c4:

    st.metric(

    "🌡 Temperature",

    str(temperature)+"°C"

    )

st.divider()

# --------------------------------------------
# SENSOR DATA
# --------------------------------------------

accelerometer=round(
random.uniform(
0.5,
10
),
2
)

gyroscope=round(
random.uniform(
0,
8
),
2
)

noise=round(
random.uniform(
20,
95
),
2
)

pitch=round(
random.uniform(
100,
320
),
2
)

mfcc1=round(
random.uniform(
0.1,
1
),
3
)

mfcc2=round(
random.uniform(
0.1,
1
),
3
)

left,right=st.columns(2)

with left:

    st.markdown("## 📡 Live Sensor Data")

    st.metric(
    "Accelerometer",
    accelerometer
    )

    st.metric(
    "Gyroscope",
    gyroscope
    )

    st.metric(
    "Noise",
    str(noise)+" dB"
    )

with right:

    st.markdown("## 🎤 Voice Features")

    st.metric(
    "Pitch",
    pitch
    )

    st.metric(
    "MFCC-1",
    mfcc1
    )

    st.metric(
    "MFCC-2",
    mfcc2
    )

st.divider()

# --------------------------------------------
# MODEL STATUS
# --------------------------------------------

st.subheader("🤖 AI Models")

mc1,mc2,mc3=st.columns(3)

with mc1:

    if activity_model:
        st.success("✅ Activity Model Loaded")
    else:
        st.warning("Activity Model Missing")

with mc2:

    if emotion_model:
        st.success("✅ Emotion Model Loaded")
    else:
        st.warning("Emotion Model Missing")

with mc3:

    if keyword_model:
        st.success("✅ Keyword Model Loaded")
    else:
        st.warning("Keyword Model Missing")

st.divider()

# --------------------------------------------
# START BUTTON
# --------------------------------------------

if st.button(
"▶ Start AI Monitoring",
use_container_width=True
):

    st.session_state.monitor=True

    st.success("Monitoring Started Successfully")

if "monitor" not in st.session_state:
    st.session_state.monitor=False

# --------------------------------------------
# PLACEHOLDER
# --------------------------------------------

prediction_placeholder=st.empty()

chart_placeholder=st.empty()

history_placeholder=st.empty()
# ==========================================================
# AI MONITORING
# ==========================================================

st.markdown("## 🤖 AI Prediction Engine")

# User speech input
user_text = st.text_input(
    "🎤 Type or Speak Something",
    "Help me please"
)

if st.session_state.monitor:

    # -------------------------------
    # Activity Prediction
    # -------------------------------

    if activity_model:

        activity = activity_model.predict(
            [[accelerometer, gyroscope]]
        )[0]

        activity_prob = activity_model.predict_proba(
            [[accelerometer, gyroscope]]
        )[0]

        activity_conf = round(
            max(activity_prob) * 100,
            2
        )

    else:

        activity = "Unknown"
        activity_conf = 0

    # -------------------------------
    # Emotion Prediction
    # -------------------------------

    if emotion_model:

        emotion = emotion_model.predict(
            [[mfcc1, mfcc2, pitch]]
        )[0]

        emotion_prob = emotion_model.predict_proba(
            [[mfcc1, mfcc2, pitch]]
        )[0]

        emotion_conf = round(
            max(emotion_prob) * 100,
            2
        )

    else:

        emotion = "Unknown"
        emotion_conf = 0

    # -------------------------------
    # Keyword Detection
    # -------------------------------

    if keyword_model:

        result = keyword_model.predict(
            [user_text]
        )[0]

        keyword_prob = keyword_model.predict_proba(
            [user_text]
        )[0]

        keyword_conf = round(
            max(keyword_prob) * 100,
            2
        )

        if result == 1:
            keyword = "Emergency"
        else:
            keyword = "Safe"

    else:

        keyword = "Unknown"
        keyword_conf = 0

    # -------------------------------
    # Display Predictions
    # -------------------------------

    st.divider()

    st.subheader("🧠 AI Predictions")

    p1, p2, p3 = st.columns(3)

    with p1:

        st.metric(
            "🏃 Activity",
            activity
        )

        st.progress(activity_conf / 100)

        st.caption(
            f"Confidence : {activity_conf}%"
        )

    with p2:

        st.metric(
            "😊 Emotion",
            emotion
        )

        st.progress(emotion_conf / 100)

        st.caption(
            f"Confidence : {emotion_conf}%"
        )

    with p3:

        st.metric(
            "🗣 Keyword",
            keyword
        )

        st.progress(keyword_conf / 100)

        st.caption(
            f"Confidence : {keyword_conf}%"
        )

    # ==========================================================
    # THREAT SCORE
    # ==========================================================

    activity_scores = {

        "Standing": 20,

        "Walking": 40,

        "Running": 60,

        "Falling": 95,

        "Struggling": 100

    }

    emotion_scores = {

        "Normal": 20,

        "Fear": 70,

        "Anxiety": 80,

        "Panic": 100

    }

    activity_score = activity_scores.get(
        activity,
        20
    )

    emotion_score = emotion_scores.get(
        emotion,
        20
    )

    keyword_score = 100 if keyword == "Emergency" else 20

    context_score = random.randint(
        60,
        90
    )

    st.session_state.threat = int(

        activity_score * 0.35 +

        emotion_score * 0.30 +

        keyword_score * 0.20 +

        context_score * 0.15

    )

    threat = st.session_state.threat

    st.divider()

    st.subheader("⚠ Dynamic Threat Score")

    gauge = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=threat,

            title={"text": "Threat %"},

            gauge={

                "axis": {

                    "range": [0, 100]

                },

                "bar": {

                    "color": "red"

                },

                "steps": [

                    {

                        "range": [0, 40],

                        "color": "green"

                    },

                    {

                        "range": [40, 70],

                        "color": "orange"

                    },

                    {

                        "range": [70, 100],

                        "color": "red"

                    }

                ]

            }

        )

    )

    gauge.update_layout(height=350)

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    # -------------------------------
    # Threat Level
    # -------------------------------

    if threat < 40:

        st.success("🟢 LOW RISK")

    elif threat < 70:

        st.warning("🟡 MEDIUM RISK")

    else:

        st.error("🔴 HIGH RISK")

else:

    st.info("Press **Start AI Monitoring** to begin prediction.")



# ==========================================================
# EMERGENCY RESPONSE SYSTEM
# ==========================================================

st.divider()

st.header("🚨 Emergency Response Center")

latitude = round(random.uniform(11.00, 11.08), 6)
longitude = round(random.uniform(76.90, 77.05), 6)

# Prevent NameError
if "threat" not in st.session_state:
    st.session_state.threat = 0

threat = st.session_state.threat
if threat >= 80:

    st.error("🚨 EMERGENCY DETECTED")

    e1, e2, e3 = st.columns(3)

    with e1:
        st.success("📩 SMS Alert Sent")
        st.caption("Emergency contact notified")

    with e2:
        st.success("📞 Calling Guardian")
        st.caption("Calling emergency contact")

    with e3:
        st.success("🎤 Audio Recording")
        st.caption("Evidence recording started")

    st.divider()

    st.subheader("📍 Live GPS Location")

    emergency_map = folium.Map(
        location=[latitude, longitude],
        zoom_start=15
    )

    folium.Marker(
        [latitude, longitude],
        popup="Victim Location",
        tooltip="Emergency Location",
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(emergency_map)

    st_folium(
        emergency_map,
        width=900,
        height=400
    )

    st.divider()

    st.subheader("📋 Emergency Details")

    st.write(f"**User:** {name}")
    st.write(f"**Phone:** {phone}")
    st.write(f"**Guardian:** {guardian}")
    st.write(f"**Activity:** {activity}")
    st.write(f"**Emotion:** {emotion}")
    st.write(f"**Keyword Status:** {keyword}")
    st.write(f"**Threat Score:** {threat}%")
    st.write(f"**Location:** {latitude}, {longitude}")
    st.write(f"**Time:** {datetime.now()}")

    # ---------------------------------------
    # Save Alert
    # ---------------------------------------

    file_name = "emergency_history.csv"

    alert = pd.DataFrame({

        "Time":[datetime.now()],

        "User":[name],

        "Activity":[activity],

        "Emotion":[emotion],

        "Keyword":[keyword],

        "Threat":[threat],

        "Latitude":[latitude],

        "Longitude":[longitude],

        "Guardian":[guardian]

    })

    if os.path.exists(file_name):

        old = pd.read_csv(file_name)

        new = pd.concat([old, alert], ignore_index=True)

        new.to_csv(file_name, index=False)

    else:

        alert.to_csv(file_name, index=False)

    st.success("✔ Emergency Saved Successfully")

    report = alert.to_csv(index=False).encode()

    st.download_button(

        label="📄 Download Emergency Report",

        data=report,

        file_name="Emergency_Report.csv",

        mime="text/csv"

    )

else:

    st.success("🟢 User is Safe")

    st.info("No emergency actions are required.")

    safe_map = folium.Map(
        location=[latitude, longitude],
        zoom_start=14
    )

    folium.CircleMarker(
        [latitude, longitude],
        radius=8,
        color="green",
        fill=True
    ).add_to(safe_map)

    st_folium(
        safe_map,
        width=900,
        height=350
    )
# ==========================================================
# ANALYTICS DASHBOARD
# ==========================================================

st.divider()

st.header("📊 Analytics Dashboard")

import plotly.express as px

# -------------------------------
# Activity Analytics
# -------------------------------

activities = [

"Walking",

"Running",

"Standing",

"Falling",

"Struggling"

]

activity_values = [

random.randint(5,25),

random.randint(5,25),

random.randint(5,25),

random.randint(1,15),

random.randint(1,10)

]

pie = px.pie(

values=activity_values,

names=activities,

title="Detected Activities"

)

st.plotly_chart(

pie,

use_container_width=True

)

# -------------------------------
# Threat Trend
# -------------------------------

threat_history = pd.DataFrame({

"Minute":list(range(1,21)),

"Threat":[

random.randint(20,100)

for i in range(20)

]

})

line = px.line(

threat_history,

x="Minute",

y="Threat",

markers=True,

title="Threat Score Trend"

)

st.plotly_chart(

line,

use_container_width=True

)

# -------------------------------
# Emotion Chart
# -------------------------------

emotion_df = pd.DataFrame({

"Emotion":[

"Normal",

"Fear",

"Panic",

"Anxiety"

],

"Count":[

random.randint(10,30),

random.randint(5,20),

random.randint(2,15),

random.randint(3,12)

]

})

bar = px.bar(

emotion_df,

x="Emotion",

y="Count",

color="Emotion",

title="Detected Emotions"

)

st.plotly_chart(

bar,

use_container_width=True

)

# ==========================================================
# ALERT HISTORY
# ==========================================================

st.divider()

st.header("📜 Emergency History")

history_file="emergency_history.csv"

if os.path.exists(history_file):

    history=pd.read_csv(history_file)

    st.dataframe(

    history,

    use_container_width=True

    )

    search=st.text_input(

    "Search User"

    )

    if search!="":

        filtered=history[

        history["User"]

        .str.contains(

        search,

        case=False

        )

        ]

        st.dataframe(

        filtered,

        use_container_width=True

        )

else:

    st.info(

    "No Emergency Records Found"

    )

# ==========================================================
# DOWNLOAD COMPLETE HISTORY
# ==========================================================

if os.path.exists(history_file):

    with open(

    history_file,

    "rb"

    ) as file:

        st.download_button(

        "⬇ Download Full History",

        file,

        file_name="Emergency_History.csv"

        )

# ==========================================================
# CLEAR HISTORY
# ==========================================================

col1,col2=st.columns(2)

with col1:

    if st.button(

    "🗑 Clear History",

    use_container_width=True

    ):

        if os.path.exists(history_file):

            os.remove(history_file)

            st.success(

            "History Deleted"

            )

with col2:

    if st.button(

    "🔄 Refresh Dashboard",

    use_container_width=True

    ):

        st.rerun()

# ==========================================================
# SYSTEM STATUS
# ==========================================================

st.divider()

st.header("🖥 System Status")

s1,s2,s3,s4=st.columns(4)

with s1:

    st.metric(

    "AI Models",

    "3"

    )

with s2:

    st.metric(

    "Monitoring",

    "Running"

    if monitor else

    "Stopped"

    )

with s3:

    st.metric(

    "Threat",

    f"{threat}%"

    )

with s4:

    st.metric(

    "Emergency",

    "YES"

    if threat>=80

    else

    "NO"

    )

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(

"""

<center>

<h3>🛡 SafeNtrix</h3>

<h5>AI Powered Women Safety Monitoring System</h5>

<p>

Final Year Project Prototype

</p>

<p>

Developed using

<b>

Python

•

Streamlit

•

Machine Learning

•

Plotly

•

Folium

</b>

</p>

</center>

""",

unsafe_allow_html=True

)