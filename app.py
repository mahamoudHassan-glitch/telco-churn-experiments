"""
Telco Churn Retention Dashboard (Streamlit) — with SHAP explanations
Run locally:  streamlit run app.py
Deploy free:  share.streamlit.io  (connect your GitHub repo, choose app.py)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Churn Retention Dashboard", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- data & model
MY_URL = "https://raw.githubusercontent.com/YOUR-USERNAME/telco-churn-analysis/main/data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BACKUP_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
LOCAL_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


@st.cache_data
def load_data() -> pd.DataFrame:
    for src in (LOCAL_PATH, MY_URL, BACKUP_URL):
        try:
            df = pd.read_csv(src)
            break
        except Exception:
            continue
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.dropna(subset=["TotalCharges"]).reset_index(drop=True)


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols)])
    # Explainable model (for reasons) + calibrated model (for honest probabilities)
    explain = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000))]).fit(X, y)
    calibrated = CalibratedClassifierCV(
        Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000))]),
        method="isotonic", cv=5).fit(X, y)
    enc = explain.named_steps["prep"]
    names = [n.split("__", 1)[1] for n in enc.get_feature_names_out()]
    mean_enc = np.asarray(enc.transform(X)).mean(axis=0)
    # Map every encoded column back to its original feature (e.g. "Contract_Two year" -> "Contract")
    originals = X.columns.tolist()
    owner = [n if n in NUM_COLS else max((c for c in originals if n.startswith(c + "_")), key=len) for n in names]
    group = np.array([[o == c for c in originals] for o in owner], dtype=float)   # encoded x original
    return calibrated, explain, names, mean_enc, originals, group


def shap_values(rows: pd.DataFrame) -> np.ndarray:
    """SHAP values per ORIGINAL feature (customers x features), in log-odds.
    For a logistic regression, exact SHAP values are coef * (x - average x); one-hot
    columns are then summed back into their original feature (e.g. all Contract columns)."""
    enc = np.asarray(explain.named_steps["prep"].transform(rows))
    contrib = (enc - mean_enc) * explain.named_steps["model"].coef_[0]
    return contrib @ group


def label(col, val):
    if col in NUM_COLS:
        return f"{col} = {val:,.0f}"
    if col == "SeniorCitizen":
        return f"SeniorCitizen = {'Yes' if val == 1 else 'No'}"
    return f"{col} = {val}"


def reasons(row: pd.DataFrame, n=3):
    sv = pd.Series(shap_values(row)[0], index=input_cols).sort_values(ascending=False)
    return [label(c, row.iloc[0][c]) for c, v in sv.head(n).items() if v > 0.05]


def shap_waterfall(row: pd.DataFrame, max_display=10):
    sv = shap_values(row)[0]
    base = float(explain.named_steps["model"].intercept_[0] + explain.named_steps["model"].coef_[0] @ mean_enc)
    shown = [f"{v:,.0f}" if c in NUM_COLS else ("Yes" if v == 1 else "No") if c == "SeniorCitizen" else str(v)
             for c, v in row.iloc[0].items()]
    exp = shap.Explanation(values=sv, base_values=base, data=np.array(shown, dtype=object),
                           feature_names=input_cols)
    plt.close("all")
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 5.5)
    plt.tight_layout()
    return fig


def actions(c: pd.Series):
    out = []
    if c["Contract"] == "Month-to-month":
        out.append("Offer a discount to move to a 1- or 2-year contract")
    if c["tenure"] <= 6:
        out.append("Enrol in the new-customer onboarding programme (welcome call, setup help)")
    if c["InternetService"] != "No" and (c["TechSupport"] == "No" or c["OnlineSecurity"] == "No"):
        out.append("Offer a free 3-month trial of Tech Support / Online Security")
    if c["PaymentMethod"] == "Electronic check":
        out.append("Offer a small discount for switching to automatic payment")
    if c["InternetService"] == "Fiber optic":
        out.append("Check recent fiber service quality / outages for this customer")
    return out or ["No specific action — keep normal service"]


def band(p):
    return "🔴 High" if p >= 0.5 else ("🟠 Medium" if p >= 0.25 else "🟢 Low")


df = load_data()
model, explain, feat_names, mean_enc, input_cols, group = train_model(df)

# ---------------------------------------------------------------- sidebar
st.sidebar.header("💰 Campaign assumptions")
offer_cost = st.sidebar.number_input("Cost of one retention offer ($)", 0, 1000, 50, step=10)
success = st.sidebar.slider("Share of churners the offer keeps", 0.05, 1.0, 0.30, 0.05)
months = st.sidebar.slider("Extra months a saved customer stays", 1, 36, 12)
st.sidebar.caption("Contact a customer when the expected value of saving them is larger than the offer cost.")


def expected_value(p, monthly):
    return p * success * months * monthly - offer_cost


st.title("📉 Customer Churn Retention Dashboard")
st.caption(f"Model: calibrated logistic regression trained on {len(df):,} customers. "
           "Risk scores are probabilities — 40% means about 4 in 10 similar customers leave.")

tab1, tab2, tab3, tab4 = st.tabs(["👤 Score one customer", "📋 Score a customer list", "📊 Insights", "🔍 What drives churn (SHAP)"])

# ---------------------------------------------------------------- tab 1
with tab1:
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 3)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment method", sorted(df["PaymentMethod"].unique()), index=2)
            paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
            monthly = st.number_input("Monthly charges ($)", 15.0, 130.0, 85.0, step=5.0)
        with c2:
            st.subheader("Services")
            phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
            multi = st.radio("Multiple lines", ["No", "Yes"], horizontal=True)
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            addons = {a: st.radio(a, ["No", "Yes"], horizontal=True) for a in INTERNET_ADDONS}
        with c3:
            st.subheader("Customer")
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            senior = st.radio("Senior citizen (65+)", ["No", "Yes"], horizontal=True)
            partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
            dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        rec = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else multi,
            "InternetService": internet, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": monthly * max(tenure, 1),
        }
        for a in INTERNET_ADDONS:
            rec[a] = "No internet service" if internet == "No" else addons[a]
        row = pd.DataFrame([rec])[input_cols]
        p = float(model.predict_proba(row)[:, 1][0])
        ev = expected_value(p, monthly)

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn risk", f"{p:.0%}")
        m2.metric("Risk level", band(p))
        m3.metric("Expected value of contacting", f"${ev:,.0f}",
                  "Contact ✅" if ev > 0 else "Don't contact ❌",
                  delta_color="normal" if ev > 0 else "inverse")
        st.progress(min(p, 1.0))

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**Main reasons for this risk (SHAP)**")
            for r in reasons(row) or ["Nothing stands out — profile is low risk"]:
                st.markdown(f"- {r}")
        with r2:
            st.markdown("**Suggested actions**")
            for a in actions(row.iloc[0]):
                st.markdown(f"- {a}")

        st.markdown("#### 🔍 Why this score? (SHAP explanation)")
        st.caption("Red bars push churn risk **up**, blue bars pull it **down**, compared with the average customer. "
                   "Values are in log-odds from the explanation model.")
        st.pyplot(shap_waterfall(row), clear_figure=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    st.markdown("Upload a CSV with the same columns as the Telco dataset, or try it with a sample of 500 customers.")
    up = st.file_uploader("Customer CSV", type="csv")
    use_sample = st.checkbox("Use a sample of 500 customers from the dataset", value=up is None)

    data = None
    if up is not None:
        data = pd.read_csv(up)
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    elif use_sample:
        data = df.sample(500, random_state=1).reset_index(drop=True)

    if data is not None:
        missing = [c for c in input_cols if c not in data.columns]
        if missing:
            st.error(f"These columns are missing from your file: {', '.join(missing)}")
        else:
            scored = data.copy()
            scored["churn_risk"] = model.predict_proba(scored[input_cols])[:, 1]
            scored["risk_level"] = scored["churn_risk"].apply(band)
            scored["expected_value_$"] = expected_value(scored["churn_risk"], scored["MonthlyCharges"]).round(0)
            scored["contact"] = np.where(scored["expected_value_$"] > 0, "Yes", "No")
            sv_all = pd.DataFrame(shap_values(scored[input_cols]), columns=input_cols, index=scored.index)
            top_feat = sv_all.idxmax(axis=1)
            scored["main_reason"] = [label(f, scored.at[i, f]) for i, f in top_feat.items()]
            scored = scored.sort_values("churn_risk", ascending=False)

            to_contact = scored[scored["contact"] == "Yes"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Customers scored", f"{len(scored):,}")
            k2.metric("High risk (≥50%)", f"{(scored['churn_risk'] >= 0.5).sum():,}")
            k3.metric("Recommended to contact", f"{len(to_contact):,}")
            k4.metric("Expected campaign value", f"${to_contact['expected_value_$'].sum():,.0f}")

            show_cols = ["customerID"] if "customerID" in scored.columns else []
            show_cols += ["churn_risk", "risk_level", "contact", "expected_value_$", "main_reason",
                          "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges"]
            st.dataframe(scored[show_cols].style.format({"churn_risk": "{:.0%}", "MonthlyCharges": "${:.2f}"}),
                         width="stretch", height=420)
            st.download_button("⬇️ Download contact list (CSV)",
                               to_contact[show_cols].to_csv(index=False).encode(),
                               "retention_contact_list.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.markdown(f"Overall churn rate: **{(df['Churn'] == 'Yes').mean():.1%}** of {len(df):,} customers")
    col = st.selectbox("Show churn rate by", ["Contract", "InternetService", "PaymentMethod",
                                              "TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"])
    rates = (df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
             .round(1).rename("Churn rate (%)"))
    st.bar_chart(rates)
    tg = pd.cut(df["tenure"], [0, 6, 12, 24, 48, 72], include_lowest=True,
                labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    st.markdown("**Churn rate by tenure (months)**")
    st.bar_chart(df.groupby(tg, observed=True)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
                 .round(1).rename("Churn rate (%)"))

# ---------------------------------------------------------------- tab 4
with tab4:
    st.markdown("How much each feature moves churn risk across **all customers** (mean absolute SHAP value).")
    sv_full = pd.DataFrame(shap_values(df[input_cols]), columns=input_cols)
    importance = sv_full.abs().mean().sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance.index, importance.values, color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("Most important churn drivers")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    feat = st.selectbox("See how one feature affects risk", ["Contract", "tenure", "InternetService",
                                                             "PaymentMethod", "TechSupport", "MonthlyCharges"])
    eff = pd.DataFrame({"value": df[feat], "SHAP value": sv_full[feat]})
    if feat in NUM_COLS:
        st.scatter_chart(eff, x="value", y="SHAP value")
    else:
        st.bar_chart(eff.groupby("value")["SHAP value"].mean().sort_values())
    st.caption("Above 0 = raises churn risk, below 0 = lowers it, compared with the average customer.")
