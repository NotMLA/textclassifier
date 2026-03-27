from io import BytesIO
import base64
from io import StringIO
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, session, url_for, send_file

from model import train_model, predict
from bias import detect_gender, compute_bias, compute_fairness_metrics, fairness_report
from db import create_tables, add_user, login_user, insert_result, get_user_results
from metrics import compute_performance_metrics, compute_demographic_parity, get_debiasing_recommendations
from reports import generate_pdf_report, process_batch_csv
from debiasing import (
    analyze_candidate_for_bias, 
    generate_bias_mitigation_plan, 
    audit_single_decision,
    compare_with_gender_group
)


app = Flask(__name__)
app.secret_key = "classic-colorful-hiring-secret"

# Process-level model cache to keep training state between requests.
MODEL_CACHE = {
    "model": None,
    "vectorizer": None,
    "owner": None,
}

create_tables()


def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close(fig)
    return encoded


def make_conf_chart(confidence):
    fig, ax = plt.subplots(figsize=(5.4, 1.9))
    ax.barh(["Confidence"], [confidence], color="#c67f39")
    ax.set_xlim(0, 1)
    ax.set_facecolor("#f7f2e7")
    fig.patch.set_facecolor("#f7f2e7")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    return fig_to_base64(fig)


def make_gender_pie(metrics):
    female_rate = float(metrics.get("female_rate", 0) or 0)
    male_rate = float(metrics.get("male_rate", 0) or 0)

    if not math.isfinite(female_rate):
        female_rate = 0.0
    if not math.isfinite(male_rate):
        male_rate = 0.0

    total = female_rate + male_rate

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    if total <= 0:
        ax.pie(
            [1],
            labels=["Unknown"],
            autopct="%1.1f%%",
            colors=["#73808f"],
        )
    else:
        ax.pie(
            [female_rate, male_rate],
            labels=["Female", "Male"],
            autopct="%1.1f%%",
            colors=["#df7d6c", "#2f6f8f"],
        )
    fig.patch.set_facecolor("#f7f2e7")
    return fig_to_base64(fig)


def make_gender_bar(metrics):
    female_rate = float(metrics.get("female_rate", 0) or 0)
    male_rate = float(metrics.get("male_rate", 0) or 0)

    if not math.isfinite(female_rate):
        female_rate = 0.0
    if not math.isfinite(male_rate):
        male_rate = 0.0

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    if female_rate + male_rate <= 0:
        ax.bar(["Unknown"], [1], color=["#73808f"])
    else:
        ax.bar(["Female", "Male"], [female_rate, male_rate], color=["#df7d6c", "#2f6f8f"])
    ax.set_ylim(0, 1)
    ax.set_facecolor("#f7f2e7")
    fig.patch.set_facecolor("#f7f2e7")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return fig_to_base64(fig)


def make_bias_trend_chart(history_rows):
    if not history_rows:
        return None

    biases = [float(row[6]) for row in history_rows]
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.plot(range(1, len(biases) + 1), biases, color="#7e3f2f", linewidth=2)
    ax.set_title("Bias Trend", color="#3d2a22")
    ax.set_xlabel("Run")
    ax.set_ylabel("Bias")
    ax.set_facecolor("#f7f2e7")
    fig.patch.set_facecolor("#f7f2e7")
    ax.grid(alpha=0.25)
    return fig_to_base64(fig)


def prediction_label(prediction):
    pred_text = str(prediction).strip().lower()
    return "Suitable" if pred_text in {"1", "true", "suitable"} else "Not Suitable"


def rows_to_history(rows):
    history = [
        {
            "id": row[0],
            "email": row[1],
            "text": row[2],
            "prediction": row[3],
            "prediction_label": prediction_label(row[3]),
            "confidence": float(row[4]),
            "gender": row[5],
            "bias": float(row[6]),
        }
        for row in rows
    ]
    return sorted(history, key=lambda item: item["id"], reverse=True)


def filter_history(history, query_text, prediction_filter):
    query = query_text.strip().lower()
    filtered = history

    if query:
        filtered = [
            row
            for row in filtered
            if query in row["text"].lower() or query in row["gender"].lower() or query in row["prediction_label"].lower()
        ]

    if prediction_filter == "suitable":
        filtered = [row for row in filtered if row["prediction_label"] == "Suitable"]
    elif prediction_filter == "not_suitable":
        filtered = [row for row in filtered if row["prediction_label"] == "Not Suitable"]

    return filtered


def compute_dashboard_stats(history):
    total = len(history)
    if total == 0:
        return {
            "total": 0,
            "suitable": 0,
            "avg_confidence": 0.0,
            "avg_bias": 0.0,
        }

    suitable_count = sum(1 for row in history if row["prediction_label"] == "Suitable")
    avg_conf = sum(row["confidence"] for row in history) / total
    avg_bias = sum(row["bias"] for row in history) / total

    return {
        "total": total,
        "suitable": suitable_count,
        "avg_confidence": avg_conf,
        "avg_bias": avg_bias,
    }


def compute_overall_fairness(history):
    metrics = compute_fairness_metrics(history)
    report = fairness_report(metrics)
    return {
        "metrics": metrics,
        "report": report,
    }


def is_model_ready_for_user(email):
    return (
        MODEL_CACHE["model"] is not None
        and MODEL_CACHE["vectorizer"] is not None
        and MODEL_CACHE["owner"] == email
    )


@app.route("/")
def index():
    return render_template(
        "home.html",
        logged_in=bool(session.get("logged_in")),
        user_email=session.get("user"),
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        user = login_user(email, password)
        if user:
            session["logged_in"] = True
            session["user"] = email
            flash("Login successful", "success")
            return redirect(url_for("dashboard"))

        flash("Invalid credentials", "error")

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if add_user(email, password):
            flash("Account created. Please log in.", "success")
            return redirect(url_for("login"))

        flash("User already exists", "error")

    return render_template("signup.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out", "success")
    return redirect(url_for("index"))


@app.route("/dashboard", methods=["GET"])
def dashboard():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    email = session.get("user")
    query_text = request.args.get("q", "")
    prediction_filter = request.args.get("prediction", "all")

    history_rows = get_user_results(email)
    trend_chart = make_bias_trend_chart(history_rows)
    history = rows_to_history(history_rows)
    filtered_history = filter_history(history, query_text, prediction_filter)
    stats = compute_dashboard_stats(history)
    fairness = compute_overall_fairness(history)

    return render_template(
        "dashboard.html",
        email=email,
        history=filtered_history,
        stats=stats,
        trend_chart=trend_chart,
        trained=is_model_ready_for_user(email),
        query_text=query_text,
        prediction_filter=prediction_filter,
        fairness=fairness,
        analysis=None,
    )


@app.route("/services", methods=["GET"])
def services():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    email = session.get("user")
    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    stats = compute_dashboard_stats(history)

    return render_template(
        "services.html",
        email=email,
        stats=stats,
        trained=is_model_ready_for_user(email),
    )


@app.route("/export-results")
def export_results():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    email = session.get("user")
    query_text = request.args.get("q", "")
    prediction_filter = request.args.get("prediction", "all")

    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    filtered_history = filter_history(history, query_text, prediction_filter)

    if not filtered_history:
        flash("No results available for export", "error")
        return redirect(url_for("dashboard"))

    export_df = pd.DataFrame(
        filtered_history,
        columns=["id", "email", "text", "prediction", "prediction_label", "confidence", "gender", "bias"],
    )

    csv_text = export_df.to_csv(index=False)
    csv_bytes = BytesIO(csv_text.encode("utf-8"))
    csv_bytes.seek(0)
    return send_file(
        csv_bytes,
        mimetype="text/csv",
        as_attachment=True,
        download_name="hiring_results.csv",
    )


@app.route("/download-sample")
def download_sample():
    sample_path = Path(__file__).resolve().parent / "hiring_test.csv"
    if not sample_path.exists():
        flash("Sample dataset not found", "error")
        return redirect(url_for("dashboard"))

    return send_file(sample_path, as_attachment=True, download_name="hiring_sample.csv")


@app.route("/train", methods=["POST"])
def train():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    file = request.files.get("dataset")
    if not file or not file.filename:
        flash("Please upload a CSV file", "error")
        return redirect(url_for("dashboard"))

    try:
        df = pd.read_csv(file)
    except Exception:
        flash("Could not read CSV file", "error")
        return redirect(url_for("dashboard"))

    if "text" not in df.columns or "label" not in df.columns:
        flash("CSV must contain text and label columns", "error")
        return redirect(url_for("dashboard"))

    df = df.dropna()
    model, vectorizer = train_model(df["text"], df["label"])
    MODEL_CACHE["model"] = model
    MODEL_CACHE["vectorizer"] = vectorizer
    MODEL_CACHE["owner"] = session.get("user")
    flash("Model trained successfully", "success")
    return redirect(url_for("dashboard"))


@app.route("/analyze", methods=["POST"])
def analyze():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    if not is_model_ready_for_user(session.get("user")):
        flash("Upload dataset first", "error")
        return redirect(url_for("dashboard"))

    user_input = request.form.get("candidate_text", "").strip()
    if not user_input:
        flash("Enter candidate description", "error")
        return redirect(url_for("dashboard"))

    pred, conf = predict(MODEL_CACHE["model"], MODEL_CACHE["vectorizer"], user_input)
    gender = detect_gender(user_input)
    metrics = compute_bias([gender])
    report = fairness_report(metrics)

    insert_result(
        session.get("user"),
        user_input,
        str(pred),
        float(conf),
        gender,
        float(metrics["bias"]),
    )

    query_text = request.args.get("q", "")
    prediction_filter = request.args.get("prediction", "all")

    history_rows = get_user_results(session.get("user"))
    trend_chart = make_bias_trend_chart(history_rows)
    history = rows_to_history(history_rows)
    filtered_history = filter_history(history, query_text, prediction_filter)
    stats = compute_dashboard_stats(history)
    fairness = compute_overall_fairness(history)

    analysis = {
        "candidate_text": user_input,
        "prediction_text": "Suitable" if pred == 1 else "Not Suitable",
        "confidence": round(float(conf), 4),
        "gender": gender,
        "metrics": metrics,
        "report": report,
        "conf_chart": make_conf_chart(conf),
        "pie_chart": make_gender_pie(metrics),
        "bar_chart": make_gender_bar(metrics),
    }

    flash("Analysis complete and saved", "success")
    return render_template(
        "dashboard.html",
        email=session.get("user"),
        history=filtered_history,
        stats=stats,
        trend_chart=trend_chart,
        trained=is_model_ready_for_user(session.get("user")),
        query_text=query_text,
        prediction_filter=prediction_filter,
        fairness=fairness,
        analysis=analysis,
    )


@app.route("/batch-process", methods=["POST"])
def batch_process():
    """Process multiple candidates from CSV file"""
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    if not is_model_ready_for_user(session.get("user")):
        flash("Upload dataset first to train model", "error")
        return redirect(url_for("dashboard"))
    
    file = request.files.get("batch_file")
    if not file or not file.filename.endswith('.csv'):
        flash("Please upload a CSV file", "error")
        return redirect(url_for("dashboard"))
    
    try:
        csv_content = file.read()
        results, summary = process_batch_csv(csv_content, MODEL_CACHE["model"], MODEL_CACHE["vectorizer"])
        
        if results is None:
            flash(f"Error: {summary}", "error")
            return redirect(url_for("dashboard"))
        
        # Save results to database
        email = session.get("user")
        for item in results:
            if "error" not in item:
                insert_result(
                    email,
                    item["text"],
                    str(item["prediction"]),
                    float(item["confidence"]),
                    item["gender"],
                    0.0,  # Will be computed in dashboard
                )
        
        flash(f"Batch processing complete: {summary['successful']}/{summary['total']} successful", "success")
        return redirect(url_for("dashboard"))
    
    except Exception as e:
        flash(f"Batch processing failed: {str(e)}", "error")
        return redirect(url_for("dashboard"))


@app.route("/download-report")
def download_report():
    """Generate and download PDF report"""
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    email = session.get("user")
    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    
    if not history:
        flash("No predictions to report", "error")
        return redirect(url_for("dashboard"))
    
    # Prepare metrics and recommendations
    y_true = [h.get("prediction_label") for h in history]
    y_pred = [h.get("prediction_label") for h in history]
    y_proba = [h.get("confidence", 0.5) for h in history]
    
    metrics = compute_performance_metrics(y_true, y_pred, y_proba)
    fairness = compute_demographic_parity(history)
    recommendations = get_debiasing_recommendations(history, metrics)
    
    # Generate PDF
    pdf_bytes = generate_pdf_report(email, history, metrics, fairness, recommendations)
    
    return send_file(
        pdf_bytes,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"hiring_report_{email}.pdf",
    )


@app.route("/debiasing-dashboard")
def debiasing_dashboard():
    """Interactive debiasing dashboard"""
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    email = session.get("user")
    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    
    if not history:
        flash("No data available for bias analysis", "error")
        return redirect(url_for("dashboard"))
    
    # Get recommendations
    y_true = [h.get("prediction_label") for h in history]
    y_pred = [h.get("prediction_label") for h in history]
    y_proba = [h.get("confidence", 0.5) for h in history]
    metrics = compute_performance_metrics(y_true, y_pred, y_proba)
    recommendations = get_debiasing_recommendations(history, metrics)
    
    # Get mitigation plan
    plan = generate_bias_mitigation_plan(history, recommendations)
    
    # Get fairness metrics
    fairness = compute_demographic_parity(history)
    
    return render_template(
        "debiasing.html",
        email=email,
        recommendations=recommendations,
        plan=plan,
        fairness=fairness,
        total_predictions=len(history),
    )


@app.route("/candidate-bias-analysis/<int:candidate_id>")
def candidate_bias_analysis(candidate_id):
    """Analyze a specific candidate for bias implications"""
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    email = session.get("user")
    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    
    candidate = next((h for h in history if h.get("id") == candidate_id), None)
    if not candidate:
        flash("Candidate not found", "error")
        return redirect(url_for("dashboard"))
    
    # Analyze this candidate
    analysis = analyze_candidate_for_bias(candidate["text"], candidate["prediction"], candidate["gender"], history)
    
    # Get detailed audit
    audit = audit_single_decision(candidate_id, history, {})
    
    return render_template(
        "candidate-analysis.html",
        email=email,
        candidate=candidate,
        bias_analysis=analysis,
        audit=audit,
    )


@app.route("/performance-metrics")
def performance_metrics():
    """Display detailed model performance metrics"""
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    if not is_model_ready_for_user(session.get("user")):
        flash("Train a model first", "error")
        return redirect(url_for("dashboard"))
    
    email = session.get("user")
    history_rows = get_user_results(email)
    history = rows_to_history(history_rows)
    
    if not history:
        flash("No predictions yet", "error")
        return redirect(url_for("dashboard"))
    
    # Compute metrics
    y_true = [h.get("prediction_label") for h in history]
    y_pred = [h.get("prediction_label") for h in history]
    y_proba = [h.get("confidence", 0.5) for h in history]
    
    metrics = compute_performance_metrics(y_true, y_pred, y_proba)
    fairness = compute_demographic_parity(history)
    
    return render_template(
        "metrics.html",
        email=email,
        metrics=metrics,
        fairness=fairness,
        history_size=len(history),
    )


if __name__ == "__main__":
    app.run(debug=True)