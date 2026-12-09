
import streamlit as st
import joblib
import os

from database.db import (
    initialize_database,
    save_issue,
    get_all_issues,
    delete_issue
)

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="SmartIssue",
    page_icon="🐞",
    layout="wide"
)

# --------------------------------
# Initialize database
# --------------------------------

initialize_database()

# --------------------------------
# Load trained ML model
# --------------------------------

MODEL_PATH = os.path.join(
    "models",
    "smartissue_final_bundle.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

bundle = load_model()

model = bundle["model"]
vectorizer = bundle["vectorizer"]

# --------------------------------
# Application title
# --------------------------------

st.title("🐞 SmartIssue")
st.subheader("AI-Powered Software Issue Prioritization")

st.write(
    "Submit a software issue and let our machine learning "
    "model predict its priority."
)

st.divider()

# --------------------------------
# Navigation
# --------------------------------

page = st.sidebar.radio(
    "Navigation",
    ["Submit Issue", "Developer Dashboard"]
)

# --------------------------------
# Submit Issue Page
# --------------------------------

if page == "Submit Issue":

    st.header("Report a Software Issue")

    issue_title = st.text_input("Issue Title")

    issue_description = st.text_area(
        "Issue Description",
        height=150
    )

    if st.button("Submit Issue"):

        if issue_title.strip() and issue_description.strip():

            issue_text = issue_title + " " + issue_description

            features = vectorizer.transform([issue_text])

            prediction = model.predict(features)[0]

            # Save issue and prediction in SQLite
            save_issue(
                issue_title,
                issue_description,
                prediction
            )

            st.success("Issue submitted successfully!")

            st.subheader("AI Prediction")

            st.write(f"Predicted Priority: **{prediction}**")

        else:
            st.warning(
                "Please enter both title and description."
            )

# --------------------------------
# Developer Dashboard
# --------------------------------


# --------------------------------
# Developer Dashboard
# --------------------------------

elif page == "Developer Dashboard":

    st.header("Developer Dashboard")

    issues = get_all_issues()

    if not issues:
        st.info("No issues have been submitted yet.")

    else:

        # Dashboard statistics
        high_count = sum(1 for issue in issues if issue[3] == "High")
        medium_count = sum(1 for issue in issues if issue[3] == "Medium")
        low_count = sum(1 for issue in issues if issue[3] == "Low")

        col1, col2, col3 = st.columns(3)

        col1.metric("High Priority", high_count)
        col2.metric("Medium Priority", medium_count)
        col3.metric("Low Priority", low_count)

        st.divider()

        st.subheader("Reported Issues")

        for issue in issues:

            issue_id, title, description, priority, status, created_at = issue

            if priority == "High":
                color = "🔴"
            elif priority == "Medium":
                color = "🟠"
            else:
                color = "🟢"

            with st.expander(
                f"{color} {priority} | {title} | Issue #{issue_id}"
            ):

                st.write("**Description:**")
                st.write(description)

                st.write(f"**Priority:** {priority}")
                st.write(f"**Status:** {status}")
                st.caption(f"Submitted: {created_at}")

                st.divider()

                confirm_delete = st.checkbox(
                    "I want to delete this issue",
                    key=f"confirm_delete_{issue_id}"
                )

                if st.button(
                    "🗑️ Delete Issue",
                    key=f"delete_{issue_id}",
                    disabled=not confirm_delete
                ):
                    delete_issue(issue_id)

                    st.success("Issue deleted successfully!")

                    st.rerun()
