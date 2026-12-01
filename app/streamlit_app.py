"""Streamlit UI:  python -m fakejob app   (or: streamlit run app/streamlit_app.py)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from fakejob import config, db, train
from fakejob.data import read_csv_safe
from fakejob.explain import highlight_html
from fakejob.predict import FakeJobDetector

st.set_page_config(page_title="Fake Job Detector", page_icon="🛡️", layout="wide")

EXAMPLES = {
    "- choose an example -": {},
    "Suspicious: work-from-home scam": {
        "title": "Data Entry Operator - Work From Home", "company_profile": "",
        "description": "URGENT HIRING!!! Earn $5000 per week from home. No experience needed. A refundable "
                       "registration fee of $50 is required. Contact our HR on WhatsApp or send your bank "
                       "details to hr.jobs21@gmail.com.",
        "requirements": "Basic computer knowledge.", "logo": False},
    "Looks legitimate: Python developer": {
        "title": "Python Developer",
        "company_profile": "Brightpath Systems is a growing software company with over 200 employees.",
        "description": "Design and maintain REST APIs, write clean tested code, take part in code reviews and "
                       "optimise database queries. You will work with product and design teams every sprint "
                       "and help monitor the performance of our services in production.",
        "requirements": "Bachelor's degree in Computer Science, strong Python and SQL, Git experience.",
        "logo": True},
    "Subtle: professional text, one warning sign": {
        "title": "Operations Coordinator",
        "company_profile": "",
        "description": "Coordinate daily operations across teams, maintain vendor relationships and prepare "
                       "weekly status reports. Selected candidates will be asked to share bank details for "
                       "salary setup. Final interview will be held on Telegram.",
        "requirements": "Strong organisational skills and proficiency in Excel.", "logo": False},
}
ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}
RISK_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}


@st.cache_resource(show_spinner=False)
def _load_detector(_mtime: float):
    return FakeJobDetector()


def get_detector():
    """Returns (detector, error_message)."""
    if not config.MODEL_PATH.exists():
        return None, "No trained model found."
    try:
        return _load_detector(config.MODEL_PATH.stat().st_mtime), None
    except Exception as exc:
        return None, str(exc)


def _load_example():
    ex = EXAMPLES.get(st.session_state.get("example"), {})
    for key in ("title", "company_profile", "description", "requirements"):
        st.session_state[f"f_{key}"] = ex.get(key, "")
    st.session_state["f_logo"] = ex.get("logo", True)
    st.session_state.pop("result", None)


def _analyse(det):
    s = st.session_state
    job = {"title": s.get("f_title", ""), "company_profile": s.get("f_company_profile", ""),
           "description": s.get("f_description", ""), "requirements": s.get("f_requirements", ""),
           "has_company_logo": int(s.get("f_logo", True))}
    if not (job["title"].strip() or job["description"].strip()):
        s["error"], s["result"] = "Enter at least a job title or a description.", None
        return
    if any(len(v) > config.MAX_FIELD_CHARS for v in job.values() if isinstance(v, str)):
        s["error"], s["result"] = f"A field is longer than {config.MAX_FIELD_CHARS} characters.", None
        return
    try:
        res = det.predict_one(job)
        s.update(error=None, result=res, job=job, feedback_done=False)
        try:
            s["result_id"] = db.log_prediction(job, res)
        except Exception:
            s["result_id"] = None  # history problems must never block a prediction
    except Exception as exc:
        s["error"], s["result"] = f"Could not analyse this posting: {exc}", None


def _feedback(correct: bool):
    pid = st.session_state.get("result_id")
    if pid is not None:
        try:
            db.add_feedback(pid, correct)
        except Exception:
            pass
    st.session_state["feedback_done"] = True


def render_result(res, job):
    m1, m2, m3 = st.columns(3)
    m1.metric("Verdict", res["label"])
    m2.metric("Fraud probability", f"{res['fraud_probability']:.1%}")
    m3.metric("Risk level", f"{RISK_ICON[res['risk_level']]} {res['risk_level']}")
    st.progress(min(max(res["fraud_probability"], 0.0), 1.0))
    for w in res["warnings"]:
        st.warning(w)
    left, right = st.columns(2)
    with left:
        st.subheader("Red flags")
        if res["red_flags"]:
            for f in res["red_flags"]:
                ev = f" - _{f['evidence']}_" if f["evidence"] else ""
                st.write(f"{ICON[f['severity']]} **{f['label']}**{ev}")
        else:
            st.success("No rule-based red flags found.")
        st.subheader("What to do")
        for tip in res["advice"]:
            st.write(f"• {tip}")
    with right:
        if res["top_words"]:
            st.subheader("Words pushing towards 'fake'")
            st.bar_chart(pd.DataFrame(res["top_words"]).set_index("word")["impact"])
        c = res["contacts"]
        if c["emails"] or c["phones"] or c["urls"]:
            st.subheader("Contact details found")
            for e in c["emails"]:
                st.write(f"✉️ {e}" + ("  ⚠️ free email" if e in c["free_email_addresses"] else ""))
            for p in c["phones"]:
                st.write(f"📞 {p}")
            for u in c["urls"]:
                st.write(f"🔗 {u}")
    with st.expander("Posting text with suspicious phrases highlighted"):
        text = " ".join(job.get(k, "") for k in ("title", "company_profile", "description", "requirements")).strip()
        st.markdown(highlight_html(text), unsafe_allow_html=True)
    if st.session_state.get("feedback_done"):
        st.success("Thanks for the feedback!")
    else:
        st.write("Was this result correct?")
        b1, b2, _ = st.columns([1, 1, 6])
        b1.button("👍 Yes", on_click=_feedback, args=(True,), key="fb_yes")
        b2.button("👎 No", on_click=_feedback, args=(False,), key="fb_no")
    st.caption("Decision-support tool, not a guarantee. Always verify the company independently.")


st.title("🛡️ Fake Job Posting Detector")
st.caption("NLP (TF-IDF + scikit-learn) + rule-based red flags, with explanations.")

det, err = get_detector()
if det is None:
    st.error(err)
    st.code("python -m fakejob train --data data/fake_job_postings.csv")
    if st.button("Train a quick DEMO model on synthetic data (about 10 seconds)"):
        with st.spinner("Training ..."):
            try:
                train.run(synthetic=True, models=("lr",), folds=3, verbose=False)
            except Exception as exc:
                st.error(f"Training failed: {exc}")
            else:
                st.rerun()
    st.stop()

with st.sidebar:
    st.header("Model")
    st.write(f"**{det.bundle['model_name']}**")
    st.write(f"Data: **{det.bundle.get('data_source')}**")
    st.write(f"Threshold: {det.threshold:.2f}")
    for n in det.notices:
        st.warning(n)
if det.bundle.get("data_source") == "synthetic":
    st.warning("This model was trained on SYNTHETIC demo data. Train on the real dataset for real results.")

tab_check, tab_batch, tab_hist, tab_model, tab_help = st.tabs(
    ["🔍 Check a job", "📄 Batch CSV", "🕘 History & analytics", "📊 Model report", "❓ Help"])

with tab_check:
    st.selectbox("Try an example", list(EXAMPLES), key="example", on_change=_load_example)
    c1, c2 = st.columns(2)
    c1.text_input("Job title", key="f_title")
    c2.text_area("Company profile", key="f_company_profile", height=80)
    st.text_area("Job description *", key="f_description", height=170)
    st.text_area("Requirements", key="f_requirements", height=80)
    st.session_state.setdefault("f_logo", True)
    st.checkbox("Posting shows a company logo", key="f_logo")
    st.button("Analyse posting", type="primary", on_click=_analyse, args=(det,))
    if st.session_state.get("error"):
        st.warning(st.session_state["error"])
    elif st.session_state.get("result"):
        render_result(st.session_state["result"], st.session_state.get("job", {}))

with tab_batch:
    st.write(f"Upload a CSV with columns like `title`, `description`, `company_profile`, `requirements` "
             f"(first {config.MAX_UPLOAD_ROWS} rows, max {config.MAX_UPLOAD_MB} MB). Batch checks are not saved to history.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        if up.size > config.MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
        else:
            try:
                data = read_csv_safe(up).head(config.MAX_UPLOAD_ROWS)
            except Exception as exc:
                data = None
                st.error(f"Could not read this CSV: {exc}")
            if data is not None:
                if not {"title", "description"} & set(data.columns):
                    st.error("The CSV needs at least a 'title' or 'description' column.")
                else:
                    records, results = data.to_dict("records"), []
                    bar = st.progress(0.0)
                    for i in range(0, len(records), config.BATCH_CHUNK):
                        results.extend(det.predict_many(records[i:i + config.BATCH_CHUNK]))
                        bar.progress(min(1.0, (i + config.BATCH_CHUNK) / len(records)))
                    out = data.copy()
                    out["label"] = [r["label"] for r in results]
                    out["fraud_probability"] = [r["fraud_probability"] for r in results]
                    out["risk_level"] = [r["risk_level"] for r in results]
                    out["red_flags"] = [", ".join(f["code"] for f in r["red_flags"]) for r in results]
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Rows checked", len(out))
                    k2.metric("Flagged fraudulent", int((out["label"] == "Fraudulent").sum()))
                    k3.metric("High risk", int((out["risk_level"] == "High").sum()))
                    st.dataframe(out)
                    st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                                       "predictions.csv", "text/csv")

with tab_hist:
    try:
        stats, hist = db.get_stats(), db.get_history(200)
    except Exception as exc:
        stats, hist = None, []
        st.error(f"History database problem: {exc}")
    if stats:
        a, b, c, d = st.columns(4)
        a.metric("Postings checked", stats["total_checked"])
        b.metric("Flagged fraudulent", stats["fraudulent"])
        c.metric("Fraud share", f"{stats['fraud_share']:.1%}")
        d.metric("Marked correct by users",
                 "-" if stats["feedback_marked_correct"] is None else f"{stats['feedback_marked_correct']:.0%}",
                 help=f"{stats['feedback_count']} feedback votes")
        if stats["by_risk"]:
            st.bar_chart(pd.Series(stats["by_risk"], name="checks"))
    if hist:
        table = pd.DataFrame(hist).drop(columns=["flags_json"])
        st.dataframe(table)
        st.download_button("Export history (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "history.csv", "text/csv")
        if st.checkbox("I want to delete all history"):
            if st.button("Delete history"):
                db.clear_history()
                st.rerun()
    else:
        st.info("No checks yet.")

with tab_model:
    if config.METRICS_PATH.exists():
        info = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
        st.write(f"**Model:** {info['model_name']} · **data:** {info['data_source']} · {info['n_rows']} rows · trained {info['trained_at']}")
        m = info["metrics"]
        for col, key in zip(st.columns(6), ["precision", "recall", "f1", "roc_auc", "pr_auc", "accuracy"]):
            col.metric(key.upper().replace("_", "-"), m[key])
        g = info.get("grouped_holdout")
        if g:
            st.markdown("**Unseen-company check** (whole companies held out - the stricter, more honest estimate)")
            for col, key in zip(st.columns(5), ["precision", "recall", "f1", "roc_auc", "pr_auc"]):
                col.metric(key.upper().replace("_", "-"), g[key])
            st.caption(f"Based on {g['n_test_fraud']} fraudulent postings in this check, so expect wide uncertainty.")
        st.dataframe(pd.DataFrame(info["cv_comparison"]))
        imgs = [config.MODEL_DIR / n for n in ("confusion_matrix.png", "pr_curve.png", "roc_curve.png")]
        for col, img in zip(st.columns(3), imgs):
            if img.exists():
                col.image(str(img))
        for fname, title in (("top_features.csv", "Most influential features"),
                             ("errors.csv", "Error analysis: most confident mistakes on the test set")):
            p = config.MODEL_DIR / fname
            if p.exists():
                with st.expander(title):
                    st.dataframe(pd.read_csv(p, encoding="utf-8-sig"))
        rep = config.MODEL_DIR / "report.md"
        if rep.exists():
            st.download_button("Download training report", rep.read_text(encoding="utf-8"), "report.md")
    else:
        st.info("No training report yet.")

with tab_help:
    st.markdown("""
**How it works:** the posting text is cleaned and converted to TF-IDF features, combined with extra signals (logo,
salary, company profile ...). A classifier gives a fraud probability; separate rules explain *why* (fees, WhatsApp,
free email, unrealistic pay ...).

**Limits:** English only; trained on older postings; short texts are unreliable. It supports your judgement - it does
not replace verifying the company yourself.

**Never** pay money, or share bank / OTP / ID details, to get a job.
""")
