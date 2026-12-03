"""Plain-text / Markdown analysis report (no extra dependencies)."""
from __future__ import annotations

from datetime import UTC, datetime


def build_report(job: dict, a: dict) -> str:
    """A readable report of one analysis. ``a`` is the dict returned by analysis.analyse()."""
    m, c, comp, cc = a["scam_risk"], a["model"], a["completeness"], a["company_check"]
    L = [
        "# Job Posting Analysis Report",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}", "",
        f"## Verdict: {a['verdict_label']}", a["headline"], "",
        "## Indicators (independent of each other)",
        f"- Scam risk (evidence-based): {m['percent']}%",
        f"- ML model score (similarity to fraudulent training postings, not a verified probability): {c['percent']}%",
        f"- Information completeness: {comp['percent']}%",
        f"- Company / contact checks: {cc['status']}", "",
    ]
    if job.get("title"):
        L.insert(2, f"Job title: {job['title']}")
    L.append("## Red flags and evidence")
    if a["findings"]:
        for f in a["findings"]:
            L.append(f"- [{f['severity'].upper()}] {f['label']}: \"{f['evidence']}\"")
            L.append(f"    Why it matters: {f['why']}")
            L.append(f"    What to do: {f['action']}")
    else:
        L.append("- No scam patterns were found in the text.")
    if a["ignored"]:
        L += ["", "## Phrases NOT counted"]
        L += [f"- \"{i['evidence']}\": {i['reason']}" for i in a["ignored"]]
    L += ["", "## Company and contact checks (offline)"]
    L += [f"- {x['name']}: {x['result']}" + (f" ({x['detail']})" if x["detail"] else "") for x in cc["checks"]]
    if cc["links"]:
        L += ["- Verify yourself:"] + [f"    {x['label']}: {x['url']}" for x in cc["links"]]
    L += [f"- Note: {cc['note']}", "", "## Missing information"]
    L += [f"- {x}" for x in comp["missing"]] or ["- Nothing important is missing."]
    L += ["", "## Recommended actions"] + [f"{i}. {s}" for i, s in enumerate(a["next_steps"], 1)]
    L += ["", "## Limitations"] + [f"- {x}" for x in a["limitations"]]
    return "\n".join(L) + "\n"
