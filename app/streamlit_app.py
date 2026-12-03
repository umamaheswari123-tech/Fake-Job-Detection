"""Streamlit UI:  python -m fakejob app   (or: streamlit run app/streamlit_app.py)"""
import contextlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from fakejob import config, db, docs, train
from fakejob.data import read_csv_safe
from fakejob.explain import highlight_html, md_safe
from fakejob.predict import FakeJobDetector
from fakejob.report import build_report

st.set_page_config(page_title=config.PROJECT_NAME, page_icon="🛡️", layout="wide")

EXAMPLES = {
    "- choose an example -": {},
    "Internship that asks for money": {
        "title": "Software Development Intern", "company_name": "Example Tech Solutions", "company_profile": "",
        "description": "Software internship for freshers. Registration fee Rs 1500 for internship certificate and training "
                       "kit. Limited seats, apply now. Contact our HR on WhatsApp 98XXXXXX10 or hr.examplejobs@gmail.com.",
        "requirements": "Basic knowledge of programming.", "logo": False},
    "Work-from-home scam": {
        "title": "Data Entry Operator - Work From Home", "company_name": "", "company_profile": "",
        "description": "URGENT HIRING!!! Earn $5000 per week from home. No experience needed. A refundable "
                       "registration fee of $50 is required. Contact our HR on WhatsApp or send your bank "
                       "details to hr.jobs21@gmail.com.",
        "requirements": "Basic computer knowledge.", "logo": False},
    "Looks legitimate: Python developer": {
        "title": "Python Developer", "company_name": "Brightpath Systems",
        "company_profile": "Brightpath Systems is a growing software company with over 200 employees.",
        "description": "Full-time role in Hyderabad. You will design and maintain REST APIs, write clean tested code, take "
                       "part in code reviews and optimise database queries. You will work with product and design teams "
                       "every sprint and help monitor our services in production. We never ask candidates for any fee. "
                       "Apply through careers.brightpath.example or write to talent@brightpath.example.",
        "requirements": "Bachelor's degree in Computer Science, strong Python and SQL, 2+ years of Git experience.",
        "logo": True},
    "Too little information": {
        "title": "Software Developer", "company_name": "", "company_profile": "",
        "description": "Software developer needed. Good salary. Apply now.", "requirements": "", "logo": True},
}
ICON = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "ℹ️", "model": "🤖"}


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
    for key in ("title", "company_name", "company_profile", "description", "requirements"):
        st.session_state[f"f_{key}"] = ex.get(key, "")
    st.session_state["f_logo"] = ex.get("logo", True)
    st.session_state.pop("result", None)


def _analyse(det):
    s = st.session_state
    job = {"title": s.get("f_title", ""), "company_name": s.get("f_company_name", ""),
           "company_profile": s.get("f_company_profile", ""), "description": s.get("f_description", ""),
           "requirements": s.get("f_requirements", ""), "has_company_logo": int(s.get("f_logo", True))}
    if not (job["title"].strip() or job["description"].strip()):
        s["error"], s["result"] = "Paste the job posting text (or upload the offer letter) first.", None
        return
    if any(len(v) > config.MAX_FIELD_CHARS for v in job.values() if isinstance(v, str)):
        s["error"], s["result"] = f"A field is longer than {config.MAX_FIELD_CHARS} characters.", None
        return
    try:
        res = det.predict_one(job)
        s.update(error=None, result=res, job=job, feedback_done=False)
        try:
            s["result_id"] = db.log_prediction(job, res)
            s.setdefault("my_ids", []).append(s["result_id"])   # this visitor's own checks (privacy: see History tab)
        except Exception:
            s["result_id"] = None  # history problems must never block a prediction
    except Exception as exc:
        s["error"], s["result"] = f"Could not analyse this posting: {md_safe(exc)}", None


def _feedback(correct: bool):
    pid = st.session_state.get("result_id")
    if pid is not None:
        with contextlib.suppress(Exception):
            db.add_feedback(pid, correct)
    st.session_state["feedback_done"] = True


def _verdict_box(a):
    text = f"**{a['icon']} {a['verdict_label']}**\n\n{md_safe(a['headline'])}"
    {"HIGH_RISK": st.error, "SUSPICIOUS": st.warning, "INSUFFICIENT": st.info,
     "LIKELY_LEGITIMATE": st.success}[a["verdict"]](text)


def render_result(res, job):
    a = res["analysis"]
    _verdict_box(a)
    for w in a["warnings"]:
        st.warning(w)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Scam risk", f"{a['scam_risk']['percent']}%",
              help="Based only on the evidence found (see the breakdown). It is not a probability.")
    k2.metric("ML model score", f"{a['model']['percent']}%",
              help="How much the text resembles fraudulent postings in the 2012-2014 training data. NOT a verified probability.")
    k3.metric("Info completeness", f"{a['completeness']['percent']}%",
              help="How many key job details are present. A complete posting is not automatically genuine.")
    k4.metric("Company / contact checks", a["company_check"]["status"].split(" (")[0],
              help="Offline checks of e-mails and links only. No website lookup is performed.")

    st.subheader("What to do next")
    for i, step in enumerate(a["next_steps"], 1):
        st.write(f"{i}. {step}")

    with st.expander("Why this verdict?", expanded=True):
        if a["reasons"]:
            for r in a["reasons"]:
                st.write(f"• {md_safe(r)}")
        else:
            st.write("• No scam indicators found and no model alert.")
        st.caption("Scam risk = evidence found (each kind of evidence counted once) + the ML model alert. "
                   "Method: docs/SCORING_METHOD.md")

    with st.expander("Risk breakdown", expanded=False):
        rows = []
        for row in a["breakdown"]:
            if row["category"] in ("Job description quality", "ML model"):
                mark = "ℹ️"
            else:
                mark = "⚠️" if row["status"] == "found" else "✅"
            detail = "; ".join(f"{ICON.get(i['severity'], '')} {i['label']}" + (f" (\u201c{i['evidence']}\u201d)" if i["evidence"] else "")
                               for i in row["items"][:4])
            rows.append({"Factor": row["category"], "Status": f"{mark} {row['status']}", "Details": detail})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander(f"Evidence explorer ({len(a['findings'])} finding(s))", expanded=bool(a["findings"])):
        text = a["text"]
        if text:
            st.markdown(highlight_html(text, a["spans"]), unsafe_allow_html=True)
        for f in a["findings"]:
            ev = f" \u2014 \u201c{md_safe(f['evidence'])}\u201d" if f["evidence"] else ""
            st.markdown(f"**{ICON[f['severity']]} {md_safe(f['label'])}** ({f['severity']}){ev}")
            st.caption(f"Why it matters: {md_safe(f['why'])}  \nWhat to do: {md_safe(f['action'])}")
        if a["ignored"]:
            st.markdown("**Phrases that were NOT counted**")
            for i in a["ignored"]:
                st.caption(f"\u201c{md_safe(i['evidence'])}\u201d: {md_safe(i['reason'])}")
        if a["scam_types"]:
            st.markdown("**Scam patterns these findings resemble:** " + ", ".join(t["type"] for t in a["scam_types"]))

    with st.expander("Company & contact checks", expanded=False):
        cc = a["company_check"]
        st.write(f"**Status: {cc['status']}**")
        st.dataframe(pd.DataFrame(cc["checks"]).rename(columns={"name": "Check", "result": "Result", "detail": "Detail"}),
                     hide_index=True)
        for link in cc["links"]:
            st.markdown(f"- [{md_safe(link['label'])}]({link['url']})")
        st.caption(cc["note"])
        c = a["contacts"]
        if c["emails"] or c["phones"] or c["urls"]:
            st.write("Contact details found: " + ", ".join(md_safe(x) for x in c["emails"] + c["phones"] + c["urls"]))

    with st.expander("ML model analysis", expanded=False):
        m = a["model"]
        st.write(f"Model score **{m['percent']}%** (threshold {m['threshold']:.0%}). {m['note']}")
        w = m["top_words"]
        c1, c2 = st.columns(2)
        if w["fake"]:
            c1.write("Words pushing towards **fake**")
            c1.bar_chart(pd.DataFrame(w["fake"]).set_index("word")["impact"])
        if w["legit"]:
            c2.write("Words pushing towards **legitimate**")
            c2.bar_chart(pd.DataFrame(w["legit"]).assign(impact=lambda d: -d["impact"]).set_index("word")["impact"])
        st.caption("These are the model's learned weights. Some words are quirks of the training data (company names, "
                   "industries), and the model has seen very few fee scams, so it can even treat words like "
                   "'registration' or 'internship' as harmless. Correlation is not proof of fraud.")

    with st.expander("Information completeness", expanded=False):
        c1, c2 = st.columns(2)
        c1.write("Present")
        for x in a["completeness"]["present"]:
            c1.write(f"✅ {x}")
        c2.write("Missing")
        for x in a["completeness"]["missing"]:
            c2.write(f"➖ {x}")

    st.download_button("Download this analysis (Markdown report)", build_report(job, a), "job_analysis_report.md", "text/markdown")
    if st.session_state.get("feedback_done"):
        st.success("Thanks for the feedback!")
    else:
        st.write("Was this result helpful and correct?")
        b1, b2, _ = st.columns([1, 1, 6])
        b1.button("👍 Yes", on_click=_feedback, args=(True,), key="fb_yes")
        b2.button("👎 No", on_click=_feedback, args=(False,), key="fb_no")
    st.caption(" ".join(a["limitations"][:1]) + " This tool supports your judgement; it does not replace it.")


st.title(config.PROJECT_NAME)
st.caption("Paste a job or internship offer. You get a clear verdict, the evidence behind it, and what to do next.")

det, err = get_detector()
if det is None:
    st.error(md_safe(err))
    st.code("python -m fakejob train --data data/fake_job_postings.csv")
    if st.button("Train a quick DEMO model on synthetic data (about 10 seconds)"):
        with st.spinner("Training ..."):
            try:
                train.run(synthetic=True, models=("lr",), folds=3, verbose=False)
            except Exception as exc:
                st.error(f"Training failed: {md_safe(exc)}")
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

tab_check, tab_cmp, tab_batch, tab_hist, tab_model, tab_help = st.tabs(
    ["🔍 Check a job", "⚖️ Compare", "📄 Batch CSV", "🕘 History", "📊 Model report", "❓ Help"])

with tab_check:
    st.selectbox("Try an example", list(EXAMPLES), key="example", on_change=_load_example)
    up = st.file_uploader("Upload an offer letter or job ad (optional)", type=docs.supported_types(), key="f_upload")
    if up is not None:
        sig = (up.name, up.size)
        if st.session_state.get("_upload_sig") != sig:
            st.session_state["_upload_sig"] = sig
            try:
                st.session_state["f_description"] = docs.extract_text(up.name, up.getvalue())
                st.session_state.pop("result", None)
                st.success("Text extracted. Check it below, then press Analyse.")
            except docs.DocumentError as exc:
                st.error(md_safe(exc))
            except Exception as exc:
                st.error(f"Could not read this file: {md_safe(exc)}")
    st.text_area("Paste the full job posting / offer letter text *", key="f_description", height=220,
                 placeholder="Paste everything: company, role, requirements, fees, contact details ...")
    with st.expander("Add more details (optional, improves the check)"):
        c1, c2 = st.columns(2)
        c1.text_input("Job title", key="f_title")
        c2.text_input("Company name (used for the verification links)", key="f_company_name")
        st.text_area("Company profile", key="f_company_profile", height=70)
        st.text_area("Requirements", key="f_requirements", height=70)
        st.session_state.setdefault("f_logo", True)
        st.checkbox("The posting shows a company logo", key="f_logo")
    st.button("Analyse posting", type="primary", on_click=_analyse, args=(det,))
    st.caption("Do not paste personal data (bank details, OTPs, ID numbers). The first 200 characters of each checked posting are stored for your history.")
    if st.session_state.get("error"):
        st.warning(st.session_state["error"])
    elif st.session_state.get("result"):
        render_result(st.session_state["result"], st.session_state.get("job", {}))

with tab_cmp:
    st.write("Compare two postings side by side. A more complete posting is **not** automatically safer.")
    ca, cb = st.columns(2)
    ta = ca.text_area("Posting A", height=160, key="cmp_a")
    tb = cb.text_area("Posting B", height=160, key="cmp_b")
    if st.button("Compare postings"):
        if not (ta.strip() and tb.strip()):
            st.warning("Paste both postings.")
        else:
            try:
                ra, rb = (det.predict_one({"description": ta})["analysis"], det.predict_one({"description": tb})["analysis"])
            except Exception as exc:
                st.error(f"Could not compare: {md_safe(exc)}")
            else:
                table = pd.DataFrame({
                    "": ["Verdict", "Scam risk", "ML model score", "Info completeness", "Company / contact checks", "Red flags"],
                    "A": [ra["verdict_label"].split(" - ")[0], f"{ra['scam_risk']['percent']}%", f"{ra['model']['percent']}%",
                          f"{ra['completeness']['percent']}%", ra["company_check"]["status"].split(" (")[0], len(ra["findings"])],
                    "B": [rb["verdict_label"].split(" - ")[0], f"{rb['scam_risk']['percent']}%", f"{rb['model']['percent']}%",
                          f"{rb['completeness']['percent']}%", rb["company_check"]["status"].split(" (")[0], len(rb["findings"])]})
                st.dataframe(table, hide_index=True)
                la, lb = {f["label"] for f in ra["findings"]}, {f["label"] for f in rb["findings"]}
                st.write("**Only in A:** " + (md_safe(", ".join(sorted(la - lb))) or "-"))
                st.write("**Only in B:** " + (md_safe(", ".join(sorted(lb - la))) or "-"))
                st.write("**In both:** " + (md_safe(", ".join(sorted(la & lb))) or "-"))
                ma, mb = set(ra["completeness"]["missing"]), set(rb["completeness"]["missing"])
                st.write("**Information missing only in A:** " + (", ".join(sorted(ma - mb)) or "-"))
                st.write("**Information missing only in B:** " + (", ".join(sorted(mb - ma)) or "-"))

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
                st.error(f"Could not read this CSV: {md_safe(exc)}")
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
                    out["verdict"] = [r["analysis"]["verdict_label"].split(" - ")[0] for r in results]
                    out["scam_risk_%"] = [round(100 * r["scam_risk"]) for r in results]
                    out["model_score"] = [r["model_score"] for r in results]
                    out["info_completeness_%"] = [r["info_completeness"] for r in results]
                    out["red_flags"] = [", ".join(f["code"] for f in r["red_flags"]) for r in results]
                    out["label"] = [r["label"] for r in results]
                    out["risk_level"] = [r["risk_level"] for r in results]
                    out = out.sort_values("scam_risk_%", ascending=False)
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Rows checked", len(out))
                    k2.metric("High risk", int((out["risk_level"] == "High").sum()))
                    k3.metric("Suspicious", int((out["risk_level"] == "Medium").sum()))
                    k4.metric("Insufficient info", int((out["risk_level"] == "Unknown").sum()))
                    only_risky = st.checkbox("Show only high-risk and suspicious rows")
                    st.dataframe(out[out["risk_level"].isin(["High", "Medium"])] if only_risky else out)
                    st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                                       "predictions.csv", "text/csv")

with tab_hist:
    try:
        stats = db.get_stats()
        hist = db.get_history(200) if config.SHARED_HISTORY else db.get_history_by_ids(st.session_state.get("my_ids", []))
    except Exception as exc:
        stats, hist = None, []
        st.error(f"History database problem: {md_safe(exc)}")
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
        if config.SHARED_HISTORY:
            if st.checkbox("I want to delete all history") and st.button("Delete history"):
                db.clear_history()
                st.rerun()
        elif st.button("Clear my history"):
            st.session_state["my_ids"] = []
            st.rerun()
    else:
        st.info("No checks yet.")
    if not config.SHARED_HISTORY:
        st.caption("Privacy: the table above shows only the checks made in this browser session. The totals include all visitors but never their text.")

with tab_model:
    if config.METRICS_PATH.exists():
        info = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
        st.write(f"**Model:** {info['model_name']} · **data:** {info['data_source']} · {info['n_rows']} rows · trained {info['trained_at']}")
        m = info["metrics"]
        for col, key in zip(st.columns(6), ["precision", "recall", "f1", "roc_auc", "pr_auc", "accuracy"], strict=True):
            col.metric(key.upper().replace("_", "-"), m[key])
        g = info.get("grouped_holdout")
        if g:
            st.markdown("**Unseen-company check** (whole companies held out - the stricter, more honest estimate)")
            for col, key in zip(st.columns(5), ["precision", "recall", "f1", "roc_auc", "pr_auc"], strict=True):
                col.metric(key.upper().replace("_", "-"), g[key])
            st.caption(f"Based on {g['n_test_fraud']} fraudulent postings in this check, so expect wide uncertainty.")
        st.dataframe(pd.DataFrame(info["cv_comparison"]))
        imgs = [config.MODEL_DIR / n for n in ("confusion_matrix.png", "pr_curve.png", "roc_curve.png")]
        for col, img in zip(st.columns(3), imgs, strict=True):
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
**How the verdict is made** - four independent layers, none can silently overrule another:
1. **Scam patterns** - context-aware rules (fees, OTP/bank requests, WhatsApp-only hiring, guaranteed jobs ...). A phrase like
   "we never ask for a registration fee" is *not* counted. Each finding shows its exact evidence.
2. **ML model** - a TF-IDF + Linear SVM trained on 2012-2014 postings. Its score is *not* a verified probability.
3. **Contact checks** - offline look at e-mail domains and links (free e-mail, look-alike domains, shortened links).
4. **Information completeness** - how many key details are present. It says nothing about legitimacy.

**Verdicts:** Likely legitimate / Suspicious / High risk / Insufficient information. "Insufficient information" means the
text is too thin to judge; it is *not* a safety confirmation.

**Limits:** no live website, LinkedIn or registry lookup (use the links provided); English only; pattern matches are evidence,
not proof. **Never** pay money, or share bank / OTP / ID details, to get a job or internship.
""")
