import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Girls Entrepreneurship Prediction System",
    layout="wide"
)

# ---------------- Session State ----------------
if "history" not in st.session_state:
    st.session_state.history = []

if "threshold" not in st.session_state:
    st.session_state.threshold = 60.0

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

# ---------------- CSS ----------------
css_file = "styles_light.css" if st.session_state.theme == "Light" else "styles_dark.css"
with open(css_file) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------- Sidebar Navigation ----------------
st.sidebar.title("Menu")
page = st.sidebar.radio(
    "Select Page",
    ["Predict", "History", "Settings"]
)

# ---------------- Load Model ----------------
bundle = joblib.load("gradient_boosting_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

# ---------------- DATASET-BASED MAPPINGS ----------------
age_map = {"12-17":1, "18-23":2, "24-29":3, "Others":0}
education_map = {"Under graduate":1, "Higher Secondery":2, "Graduate":3, "Others":0}
startup_challenge_map = {
    "Finding a suitable business location":1,
    "Getting support from my family":2,
    "Accessing financing":3,
    "Others":0
}
legal_problem_map = {
    "Knowing how to register (having information on the steps to take, when and where":1,
    "The costs of registration with the relevant government authority/office":2,
    "Others":0
}
business_advantage_map = {
    "Able to sign and enforce legal contracts":1,
    "Able to access government support/assistance programmes":2,
    "Better access to finance, business support services and training programmes":3,
    "Able to provide more attractive working conditions for their employees":4
}
startup_reason_map = {
    "Wanted to be their own boss":1,
    "Wanted to increase their potential for a higher income":2,
    "Could not find work anywhere else":3,
    "Saw the market opportunity":4
}
info_source_map = {"Internet":1, "Television":2, "Newspapers":3, "Business association":4}
previous_job_map = {
    "Employee in another person’s private business":1,
    "Unemployed":2,
    "Full-time homemake":3,
    "Others":0
}
business_premises_map = {"Secondary or lower":1, "Vocational":2, "Higher":3, "Others":0}
business_field_map = {
    "Manufacturing":1,
    "Other services":2,
    "Trade":3,
    "Education":4,
    "Information and communication":5
}
tech_usage_map = {
    "Communicating with customers":1,
    "Communicating with suppliers":2,
    "Finding suppliers Finding customers":3,
    "Daily business operations":4
}
startup_financing_map = {"Family":1, "Personal savings":2, "Bank loan":3, "Government programmes":4}
loan_problem_map = {
    "The term of the loan is (would be) too short":1,
    "Women entrepreneurs are not taken seriously by loans officers":2,
    "Interest rates are too high":3
}
growth_problem_map = {
    "Regulations and compliance costs":1,
    "Dealing with government":2,
    "Accessing financing":3,
    "Taxation issues":4
}
family_support_map = {"Yes":3, "Maybe":2, "No":1, "Others":0}
risk_taking_map = {"Yes":3, "Maybe":2, "No":1, "Others":0}
plan_growth_map = {"Yes":1, "No":0}

# ======================================================
# ======================= PREDICT ======================
# ======================================================
if page == "Predict":

    st.markdown(
        "<h2 style='text-align:center;'>Girls Entrepreneurship Prediction System</h2>"
        "<p class='header-sub'>Survey-based ML Decision Support Tool</p>",
        unsafe_allow_html=True
    )
    st.divider()

    st.markdown(
        "<div class='section-title' style='text-align:center;'>Survey Questionnaire</div>",
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):
        age = st.selectbox("What is your Age?", list(age_map))
        education = st.selectbox("What is your Educational Status?", list(education_map))
        startup_challenge = st.selectbox("Biggest startup challenge?", list(startup_challenge_map))
        legal_problem = st.selectbox("Legal problem?", list(legal_problem_map))
        business_advantage = st.selectbox("Main advantage of making business official?", list(business_advantage_map))
        startup_reason = st.selectbox("Reason for starting business?", list(startup_reason_map))
        info_source = st.selectbox("Business information source?", list(info_source_map))
        previous_job = st.selectbox("Previous job?", list(previous_job_map))
        business_premises = st.selectbox("Business premises?", list(business_premises_map))
        business_field = st.selectbox("Business field?", list(business_field_map))
        tech_usage = st.selectbox("Technology usage?", list(tech_usage_map))
        startup_financing = st.selectbox("Startup financing source?", list(startup_financing_map))
        loan_problem = st.selectbox("Loan problem?", list(loan_problem_map))
        growth_problem = st.selectbox("Growth problem?", list(growth_problem_map))
        family_support = st.selectbox("Family support relationship?", list(family_support_map))
        risk_taking = st.selectbox("Risk-taking relationship?", list(risk_taking_map))
        plan_growth = st.selectbox("Plan to develop business?", list(plan_growth_map))

        submit = st.form_submit_button("Run Prediction", use_container_width=True)

    if submit:
        input_data = {
            "Age": age_map[age],
            "Education": education_map[education],
            "Startup_Challenges": startup_challenge_map[startup_challenge],
            "Legal_Problems": legal_problem_map[legal_problem],
            "Business_Advantage": business_advantage_map[business_advantage],
            "Startup_Reason": startup_reason_map[startup_reason],
            "Info_Source": info_source_map[info_source],
            "Previous_Job": previous_job_map[previous_job],
            "Business_Premises": business_premises_map[business_premises],
            "Business_Field": business_field_map[business_field],
            "Tech_Usage": tech_usage_map[tech_usage],
            "Startup_Financing": startup_financing_map[startup_financing],
            "Loan_Problems": loan_problem_map[loan_problem],
            "Growth_Problems": growth_problem_map[growth_problem],
            "Family_Support": family_support_map[family_support],
            "Risk_Taking": risk_taking_map[risk_taking],
            "Plan_Growth": plan_growth_map[plan_growth]
        }

        df_input = pd.DataFrame([input_data]).reindex(columns=features, fill_value=0)
        if scaler is not None:
            df_input = scaler.transform(df_input)

        prob = model.predict_proba(df_input)[0][1] * 100

        if prob >= st.session_state.threshold:
            confidence_badge = "🟢 High Confidence"
        elif prob >= 50:
            confidence_badge = "🟡 Medium Confidence"
        else:
            confidence_badge = "🔴 Low Confidence"

        st.session_state.history.append({
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Confidence (%)": round(prob, 2),
            "Badge": confidence_badge,
            "Decision": (
                "High" if prob >= st.session_state.threshold
                else "Moderate" if prob >= 50
                else "Low"
            )
        })

        st.markdown("---")
        st.markdown("<div class='section-title'>Prediction Result</div>", unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class='result-box'>
                <b>Prediction Confidence:</b> {prob:.2f}%<br>
                <b>Status:</b> {confidence_badge}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("Prediction Confidence Gauge")
        st.progress(prob / 100)
        st.caption(f"Visual confidence indicator: {prob:.2f}%")

        if prob >= st.session_state.threshold:
            st.success("High Entrepreneurial Potential")
        elif prob >= 50:
            st.info("Moderate Entrepreneurial Potential")
        else:
            st.warning("Emerging Entrepreneurial Potential")

        # ================= NEW FEATURE: CONTEXT-AWARE SUGGESTIONS =================
        st.subheader("Recommended Suggestions")

        if prob >= st.session_state.threshold:
            suggestions = [
                "You demonstrate strong entrepreneurial readiness. Consider focusing on scaling and expansion strategies.",
                "Formal business registration may help you access government and institutional support.",
                "Leveraging digital tools can further improve operational efficiency and market reach."
            ]

        elif prob >= 50:
            suggestions = [
                "Improving access to startup financing could significantly enhance entrepreneurial readiness.",
                "Strengthening business management and technical skills is recommended.",
                "Building stronger family or social support networks may increase confidence."
            ]

        else:
            suggestions = [
                "Participating in basic entrepreneurship training programs may help build foundational skills.",
                "Gaining mentorship or small-scale business experience is advised.",
                "Starting with low-risk initiatives can gradually improve entrepreneurial confidence."
            ]

        for s in suggestions:
            st.markdown(f"- {s}")

        st.info(
            "⚠️ This system provides decision support based on survey data. "
            "It should not be treated as a final or deterministic judgment."
        )

# ======================================================
# ======================= HISTORY ======================
# ======================================================
elif page == "History":

    st.markdown("<h2 style='text-align:center;'>Prediction History</h2>", unsafe_allow_html=True)
    st.divider()

    if st.session_state.history:
        df_hist = pd.DataFrame(st.session_state.history)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(df_hist))
        with col2:
            st.metric("Average Confidence", f"{df_hist['Confidence (%)'].mean():.2f}%")
        with col3:
            st.metric("Highest Confidence", f"{df_hist['Confidence (%)'].max():.2f}%")

        st.line_chart(df_hist["Confidence (%)"])
        st.dataframe(df_hist, use_container_width=True)

        csv = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Prediction History (CSV)",
            csv,
            "prediction_history.csv",
            "text/csv"
        )
    else:
        st.info("No prediction history available yet.")

# ======================================================
# ======================= SETTINGS =====================
# ======================================================
elif page == "Settings":

    st.markdown("<h2 style='text-align:center;'>Settings</h2>", unsafe_allow_html=True)
    st.divider()

    st.subheader("Appearance")
    theme_choice = st.radio(
        "Select Theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1
    )

    if theme_choice != st.session_state.theme:
        st.session_state.theme = theme_choice
        st.rerun()

    st.subheader("Prediction Threshold")
    st.session_state.threshold = st.slider(
        "Set confidence threshold for High Potential (%)",
        50.0, 80.0, st.session_state.threshold, 1.0
    )

    st.subheader("Model Summary")
    st.markdown(
        f"""
        **Algorithm:** Gradient Boosting Classifier  
        **Evaluation Metric:** F1-score  
        **Decision Threshold:** {st.session_state.threshold:.0f}%  
        **Deployment Type:** Decision Support System
        """
    )

    st.subheader("History Control")
    if st.button("Clear Prediction History"):
        st.session_state.history.clear()
        st.success("Prediction history cleared.")
