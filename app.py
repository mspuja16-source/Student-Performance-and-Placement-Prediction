
import streamlit as st
import pandas as pd
import joblib
# Custom light blue button styling
st.markdown("""
<style>
div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #87CEFA;
    color: #003366;
    border: 1px solid #5AB9EA;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #4DA6E8;
    color: white;
    border: 1px solid #4DA6E8;
}
</style>
""", unsafe_allow_html=True)


# Orange and White Theme with Automatic Dark Mode
st.markdown("""
<style>

/* GENERAL LIGHT THEME */
.stApp {
    background: #FFF9F4;
    color: #333333;
}

/* ALL HEADINGS */
h1, h2, h3, h4 {
    color: #D95D0B !important;
    font-weight: 800 !important;
}


/* MAKE EVERY QUESTION AND FIELD LABEL BOLD */
div[data-testid="stWidgetLabel"],
div[data-testid="stWidgetLabel"] *,
div[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] label,
.stSlider label,
.stNumberInput label,
.stSelectbox label {
    font-weight: 800 !important;
    color: #333333 !important;
}

/* BOLD LABELS IN DARK MODE */
@media (prefers-color-scheme: dark) {
    div[data-testid="stWidgetLabel"],
    div[data-testid="stWidgetLabel"] *,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] label,
    .stSlider label,
    .stNumberInput label,
    .stSelectbox label {
        font-weight: 800 !important;
        color: #FFFFFF !important;
    }
}

/* INPUT BOXES - LIGHT ORANGE */
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea,
div[data-baseweb="select"] > div {
    background-color: #FFB347 !important;
    color: #333333 !important;
    border: 1px solid #E99532 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

/* DROPDOWN OPTIONS */
div[role="listbox"],
div[role="option"] {
    font-weight: 600 !important;
}

/* SLIDER LABELS */
div[data-testid="stSlider"] label {
    font-weight: 700 !important;
}

/* BUTTONS */
div.stButton > button,
div.stFormSubmitButton > button {
    background: #F47721 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 22px !important;
    font-weight: 800 !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #C94F00 !important;
    color: #FFFFFF !important;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: #FFE9D6;
    border-radius: 10px;
    padding: 5px;
}

.stTabs [data-baseweb="tab"] {
    color: #A94300 !important;
    font-weight: 800 !important;
}

.stTabs [aria-selected="true"] {
    background: #F47721 !important;
    color: white !important;
    border-radius: 8px;
}

/* METRIC CARDS */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #FFD0A8;
    border-radius: 12px;
    padding: 15px;
}

/* DIVIDERS */
hr {
    border-color: #F6B27D;
}

/* AUTOMATIC DARK MODE */
@media (prefers-color-scheme: dark) {

    .stApp {
        background: #171717;
        color: #FFFFFF;
    }

    h1, h2, h3, h4 {
        color: #FF984D !important;
    }

    .stMarkdown p,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] label {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Keep input fields light orange in dark mode too */
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea,
    div[data-baseweb="select"] > div {
        background-color: #FFB347 !important;
        color: #333333 !important;
        border: 1px solid #E99532 !important;
        font-weight: 600 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: #292929;
    }

    .stTabs [data-baseweb="tab"] {
        color: #FFB477 !important;
        font-weight: 800 !important;
    }

    .stTabs [aria-selected="true"] {
        background: #F47721 !important;
        color: white !important;
    }

    div[data-testid="stMetric"] {
        background: #252525;
        border: 1px solid #8C4316;
        color: white;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: #F47721 !important;
        color: white !important;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #C94F00 !important;
        color: white !important;
    }

    hr {
        border-color: #8C4316;
    }
}

</style>
""", unsafe_allow_html=True)



st.set_page_config(
    page_title="Student Performance and Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load both trained models
@st.cache_resource
def load_models():
    academic_model = joblib.load(
        "model/student_performance_model.pkl"
    )
    placement_model = joblib.load(
        "model/placement_prediction_model.pkl"
    )
    return academic_model, placement_model


academic_model, placement_model = load_models()

# Application title
st.title("🎓 Student Performance and Placement Prediction")

st.write(
    "An AI-based application to predict student academic "
    "performance and placement outcomes."
)

st.divider()

# Two prediction sections
academic_tab, placement_tab = st.tabs([
    "📚 Academic Performance Prediction",
    "💼 Placement Prediction"
])

# --------------------------------
# ACADEMIC PERFORMANCE PREDICTION
# --------------------------------

with academic_tab:

    st.header("Academic Performance Prediction")

    st.write("Enter the student's academic details.")

    with st.form("academic_form"):

        age = st.number_input(
            "Student Age", 15, 22, 17
        )

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )

        failures = st.number_input(
            "Previous Failures", 0, 4, 0
        )

        absences = st.number_input(
            "Number of Absences", 0, 93, 2
        )

        g1 = st.slider("First Period Grade (G1)", 0, 20, 10)
        g2 = st.slider("Second Period Grade (G2)", 0, 20, 10)

        academic_submit = st.form_submit_button(
            "Predict Academic Performance"
        )

    if academic_submit:

        academic_data = pd.DataFrame([{
            "age": age,
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "G1": g1,
            "G2": g2
        }])

        prediction = academic_model.predict(academic_data)[0]
        probabilities = academic_model.predict_proba(academic_data)[0]
        confidence = probabilities[prediction] * 100

        st.subheader("Academic Prediction Result")

        if prediction == 1:
            st.success("🎉 Predicted Result: PASS")
        else:
            st.error("Predicted Result: FAIL")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

# --------------------------------
# PLACEMENT PREDICTION
# --------------------------------

with placement_tab:

    st.header("Placement Prediction")

    st.write("Enter the student's educational and placement-related details.")

    with st.form("placement_form"):

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        ssc_p = st.number_input(
            "Secondary School Percentage (SSC)",
            0.0, 100.0, 70.0
        )

        ssc_b = st.selectbox(
            "SSC Board", ["Central", "Others"]
        )

        hsc_p = st.number_input(
            "Higher Secondary Percentage (HSC)",
            0.0, 100.0, 70.0
        )

        hsc_b = st.selectbox(
            "HSC Board", ["Central", "Others"]
        )

        hsc_s = st.selectbox(
            "HSC Stream",
            ["TAMIL","ENGLISH","MATHS","COMPUTER SCIENCE","BIOLOGY","COMMERS","OTHER"]
        )

        degree_p = st.number_input(
            "Degree Percentage",
            0.0, 100.0, 70.0
        )

        degree_t = st.selectbox(
            "Degree Type",
            ["Engineering","Technology","Physical Education", "Arts","Humanities","Science", "Others"]
        )

        workex = st.selectbox(
            "Work Experience", ["Yes", "No"]
        )

        etest_p = st.number_input(
            "Employability Test Percentage",
            0.0, 100.0, 70.0
        )

        specialisation = st.selectbox(
            "MBA Specialisation",
            ["Marketing and Human Resources", "Marketing and Finance"]
        )

        mba_p = st.number_input(
            "MBA Percentage",
            0.0, 100.0, 70.0
        )

        placement_submit = st.form_submit_button(
            "Predict Placement"
        )

    if placement_submit:

        placement_data = pd.DataFrame([{
            "gender": gender,
            "ssc_p": ssc_p,
            "ssc_b": ssc_b,
            "hsc_p": hsc_p,
            "hsc_b": hsc_b,
            "hsc_s": hsc_s,
            "degree_p": degree_p,
            "degree_t": degree_t,
            "workex": workex,
            "etest_p": etest_p,
            "specialisation": specialisation,
            "mba_p": mba_p
        }])

        prediction = placement_model.predict(placement_data)[0]
        probabilities = placement_model.predict_proba(placement_data)[0]

        classes = placement_model.named_steps["classifier"].classes_
        prediction_index = list(classes).index(prediction)
        confidence = probabilities[prediction_index] * 100

        st.subheader("Placement Prediction Result")

        if prediction == "Placed":
            st.success("🎉 Predicted Result: PLACED")
        else:
            st.error("Predicted Result: NOT PLACED")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "This is an educational prediction based on a small "
            "historical dataset. It is not a guarantee of employment."
        )

st.divider()

st.caption(
    "Student Performance and Placement Prediction | "
    "Machine Learning Project"
)
