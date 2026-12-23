import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="ChurnSense", page_icon="📡", layout="wide")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
PAYMENTS = ["Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"]


# ---------- Data and model ----------
@st.cache_data
def load_data():
    data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    return data


@st.cache_resource
def train_model():
    data = load_data()
    X = data.drop(["customerID", "Churn"], axis=1)
    y = data["Churn"].map({"No": 0, "Yes": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    categorical = [c for c in X.columns if c not in NUMERIC]
    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])),
        ("smote", SMOTE(random_state=42)),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2, random_state=42))])
    model.fit(X_train, y_train)
    return model, list(X.columns), X_test, y_test


def risk_of(customers):
    """Return the churn risk (0 to 1) for one or many customers."""
    return model.predict_proba(customers[columns])[:, 1]


data = load_data()
model, columns, X_test, y_test = train_model()


# ---------- Ready-made example customers ----------
EXAMPLES = {
    "risky": dict(Contract="Month-to-month", tenure=2, MonthlyCharges=95.0,
                  InternetService="Fiber optic", PaymentMethod="Electronic check",
                  OnlineSecurity=False, TechSupport=False),
    "loyal": dict(Contract="Two year", tenure=60, MonthlyCharges=55.0,
                  InternetService="DSL", PaymentMethod="Credit card (automatic)",
                  OnlineSecurity=True, TechSupport=True),
}

DEFAULTS = dict(Contract="Month-to-month", tenure=12, MonthlyCharges=70.0,
                InternetService="DSL", PaymentMethod="Electronic check",
                OnlineSecurity=False, TechSupport=False)

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(name):
    st.session_state.update(EXAMPLES[name])


# ---------- Header ----------
st.title("📡 ChurnSense")
st.caption("Find out which customers may leave and what could keep them.")

a, b, c, d = st.columns(4)
a.metric("Customers analysed", f"{len(data):,}")
b.metric("Churn rate", f"{(data['Churn'] == 'Yes').mean():.1%}")
c.metric("Average tenure", f"{data['tenure'].mean():.0f} months")
d.metric("Average monthly bill", f"{data['MonthlyCharges'].mean():.2f}")

(predict_tab, lookup_tab, compare_tab, plan_tab,
 insight_tab, bulk_tab, model_tab) = st.tabs(
    ["🔮 Predict", "🔍 Find customer", "⚖️ Compare", "💰 Campaign planner",
     "📊 Insights", "📁 Bulk check", "🧠 Model"])

# ---------- Tab 1: single customer ----------
with predict_tab:
    left, right = st.columns([1, 1], gap="large")

    with left:
        x, y_ = st.columns(2)
        x.button("⚠️ Try a risky customer", on_click=load_example, args=("risky",))
        y_.button("💚 Try a loyal customer", on_click=load_example, args=("loyal",))

        contract = st.radio("Contract", ["Month-to-month", "One year", "Two year"],
                            key="Contract", horizontal=True)
        tenure = st.slider("Tenure (months)", 0, 72, key="tenure")
        monthly = st.slider("Monthly charges", 18.0, 120.0, key="MonthlyCharges")
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"],
                                key="InternetService")
        payment = st.selectbox("Payment method", PAYMENTS, key="PaymentMethod")

        customer = dict(Contract=contract, tenure=tenure, MonthlyCharges=monthly,
                        TotalCharges=tenure * monthly, InternetService=internet,
                        PaymentMethod=payment)

        st.write("**Add-on services**")
        boxes = st.columns(2)
        for i, service in enumerate(SERVICES):
            if internet == "No":
                customer[service] = "No internet service"
                continue
            has_it = boxes[i % 2].toggle(service, key=service)
            customer[service] = "Yes" if has_it else "No"

        with st.expander("More customer details"):
            customer["gender"] = st.selectbox("Gender", ["Female", "Male"])
            customer["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
            customer["Partner"] = "Yes" if st.checkbox("Has a partner") else "No"
            customer["Dependents"] = "Yes" if st.checkbox("Has dependents") else "No"
            phone = st.checkbox("Has phone service", value=True)
            customer["PhoneService"] = "Yes" if phone else "No"
            lines = st.checkbox("Has multiple lines", disabled=not phone)
            customer["MultipleLines"] = (("Yes" if lines else "No")
                                         if phone else "No phone service")
            customer["PaperlessBilling"] = (
                "Yes" if st.checkbox("Paperless billing", value=True) else "No")

    with right:
        row = pd.DataFrame([customer])
        risk = risk_of(row)[0]

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=risk * 100, number={"suffix": "%"},
            title={"text": "Churn risk score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#34495e"},
                   "steps": [{"range": [0, 30], "color": "#a8e6a3"},
                             {"range": [30, 50], "color": "#ffe08a"},
                             {"range": [50, 100], "color": "#ff9b9b"}]}))
        gauge.update_layout(height=300, margin=dict(t=60, b=10))
        st.plotly_chart(gauge)

        if risk >= 0.5:
            st.error("🚨 High risk: this customer is likely to leave.")
        elif risk >= 0.3:
            st.warning("👀 Medium risk: keep an eye on this customer.")
        else:
            st.success("✅ Low risk: this customer is likely to stay.")

        # What-if: change one thing at a time and predict again
        st.subheader("💡 What could lower the risk?")
        ideas = {}
        if contract != "Two year":
            ideas["Move to a two year contract"] = {"Contract": "Two year"}
        if contract == "Month-to-month":
            ideas["Move to a one year contract"] = {"Contract": "One year"}
        if "automatic" not in payment:
            ideas["Switch to automatic payment"] = {
                "PaymentMethod": "Bank transfer (automatic)"}
        for service in ["TechSupport", "OnlineSecurity"]:
            if customer[service] == "No":
                ideas[f"Add {service}"] = {service: "Yes"}

        savings = []
        for idea, change in ideas.items():
            new_risk = risk_of(pd.DataFrame([{**customer, **change}]))[0]
            if risk - new_risk > 0.005:
                savings.append((idea, new_risk))

        if savings:
            for idea, new_risk in sorted(savings, key=lambda s: s[1]):
                st.write(f"**{idea}:** {risk:.0%} → {new_risk:.0%}")
            st.caption("These are model estimates, not proof that the change will work.")
        else:
            st.write("No simple change lowers the risk much for this customer.")

        # Report and history
        report = f"ChurnSense report\nRisk score: {risk:.0%}\n\n" + "\n".join(
            f"{key}: {value}" for key, value in customer.items())
        history = st.session_state.setdefault("history", [])
        one, two = st.columns(2)
        one.download_button("📄 Download report", report, "churn_report.txt")
        if two.button("💾 Save to history"):
            history.append({"Risk %": round(float(risk) * 100, 1), "Contract": contract,
                            "Tenure": tenure, "Monthly": monthly,
                            "Internet": internet, "Payment": payment})
        if history:
            st.dataframe(pd.DataFrame(history), hide_index=True)

# ---------- Look up an existing customer ----------
with lookup_tab:
    customer_id = st.selectbox("Type or choose a customer ID", data["customerID"])
    found = data[data["customerID"] == customer_id]
    info = found.iloc[0]
    found_risk = risk_of(found)[0]

    one, two, three, four = st.columns(4)
    one.metric("Risk score", f"{found_risk:.0%}")
    two.metric("Tenure", f"{info['tenure']} months")
    three.metric("Monthly bill", f"{info['MonthlyCharges']:.2f}")
    four.metric("Actually left?", info["Churn"])
    st.progress(float(found_risk))
    st.dataframe(found.T.astype(str).rename(columns={found.index[0]: "Value"}))

# ---------- Compare two plans ----------
with compare_tab:
    st.write("Compare two offers for the same customer. "
             "Other details come from the Predict tab.")
    plans = []
    for name, box in zip(["Plan A", "Plan B"], st.columns(2)):
        with box:
            st.subheader(name)
            plan_contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"],
                index=0 if name == "Plan A" else 2, key=name + "contract")
            price = st.slider("Monthly charges", 18.0, 120.0, float(monthly),
                              key=name + "price")
            option = {**customer, "Contract": plan_contract,
                      "MonthlyCharges": price, "TotalCharges": tenure * price}
            plan_risk = risk_of(pd.DataFrame([option]))[0]
            st.metric("Risk score", f"{plan_risk:.0%}")
            st.progress(float(plan_risk))
            plans.append((plan_risk, name))
    if abs(plans[0][0] - plans[1][0]) < 0.005:
        st.info("Both plans have about the same risk.")
    else:
        st.success(f"🏆 {min(plans)[1]} has the lower churn risk.")

# ---------- Retention campaign ----------
with plan_tab:
    st.write("Choose which current customers should get a retention offer.")
    one, two, three = st.columns(3)
    cut = one.slider("Contact customers with risk above (%)", 30, 80, 60) / 100
    cost = two.number_input("Cost of one offer", 0, 1000, 50)
    success = three.slider("Offers that keep a leaving customer (%)", 0, 100, 30) / 100

    current = data[data["Churn"] == "No"].copy()
    current["RiskScore"] = (risk_of(current) * 100).round(1)
    targets = current[current["RiskScore"] >= cut * 100].sort_values(
        "RiskScore", ascending=False)

    # How often the model was right at this cut-off on unseen data
    flagged = risk_of(X_test) >= cut
    hit_rate = y_test[flagged].mean() if flagged.any() else 0

    saved = len(targets) * hit_rate * success
    revenue = targets["MonthlyCharges"].mean() * saved * 12 if len(targets) else 0
    spend = len(targets) * cost

    a, b, c, d = st.columns(4)
    a.metric("Customers to contact", f"{len(targets):,}")
    b.metric("Campaign cost", f"{spend:,.0f}")
    c.metric("Revenue kept in a year", f"{revenue:,.0f}")
    d.metric("Net gain", f"{revenue - spend:,.0f}")
    st.caption("A rough estimate based on your assumptions, not a forecast.")

    st.dataframe(targets[["customerID", "RiskScore", "Contract",
                          "tenure", "MonthlyCharges"]], hide_index=True)
    st.download_button("⬇️ Download contact list",
                       targets.to_csv(index=False), "contact_list.csv")

# ---------- Tab 2: dashboard ----------
with insight_tab:
    feature = st.selectbox("Compare churn rate by",
                           ["Contract", "PaymentMethod", "InternetService",
                            "TechSupport", "OnlineSecurity", "SeniorCitizen"])
    rates = (data.assign(rate=(data["Churn"] == "Yes") * 100)
             .groupby(feature, as_index=False)["rate"].mean())
    rates[feature] = rates[feature].astype(str)
    st.plotly_chart(px.bar(rates, x=feature, y="rate", color=feature,
                           text_auto=".1f", labels={"rate": "Churn rate (%)"}))

    number = st.radio("Distribution of", NUMERIC, horizontal=True)
    st.plotly_chart(px.histogram(data, x=number, color="Churn",
                                 barmode="overlay", nbins=30))

# ---------- Tab 3: many customers at once ----------
with bulk_tab:
    st.write("Upload a CSV with the same columns as the training data.")
    st.download_button("⬇️ Download a sample file",
                       data.drop("Churn", axis=1).head(20).to_csv(index=False),
                       "sample_customers.csv")
    upload = st.file_uploader("Customer file", type="csv")

    if upload:
        batch = pd.read_csv(upload)
        missing = [col for col in columns if col not in batch.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            batch["TotalCharges"] = pd.to_numeric(
                batch["TotalCharges"], errors="coerce").fillna(0)
            score = (risk_of(batch) * 100).round(1)
            batch = batch.drop(columns="RiskScore", errors="ignore")
            batch.insert(0, "RiskScore", score)
            batch = batch.sort_values("RiskScore", ascending=False)
            st.metric("High-risk customers", int((batch["RiskScore"] >= 50).sum()))
            st.dataframe(batch, hide_index=True)
            st.download_button("⬇️ Download results",
                               batch.to_csv(index=False), "churn_results.csv")

# ---------- Tab 4: how good is the model ----------
with model_tab:
    prob = risk_of(X_test)
    pred = (prob >= 0.5).astype(int)
    scores = {"Accuracy": accuracy_score(y_test, pred),
              "Precision": precision_score(y_test, pred),
              "Recall": recall_score(y_test, pred),
              "F1 score": f1_score(y_test, pred),
              "ROC-AUC": roc_auc_score(y_test, prob)}
    for box, (name, value) in zip(st.columns(5), scores.items()):
        box.metric(name, f"{value:.1%}")

    one, two = st.columns(2)
    labels = ["Stayed", "Left"]
    one.plotly_chart(px.imshow(
        confusion_matrix(y_test, pred), text_auto=True, x=labels, y=labels,
        labels=dict(x="Predicted", y="Actual"), title="Confusion matrix",
        color_continuous_scale="Blues"))

    importance = pd.DataFrame({
        "Feature": model.named_steps["preprocessor"].get_feature_names_out(),
        "Importance": model.named_steps["classifier"].feature_importances_})
    importance["Feature"] = importance["Feature"].str.split("__").str[1]
    two.plotly_chart(px.bar(importance.nlargest(10, "Importance").iloc[::-1],
                            x="Importance", y="Feature", orientation="h",
                            title="What the model relies on most"))
