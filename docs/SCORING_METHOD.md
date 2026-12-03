# How the verdict is calculated

Everything shown to the user comes from one function, `fakejob/analysis.py::analyse()`. The score, the red flags, the
verdict and the advice are all derived from the same list of *factors*, so they cannot contradict each other.

## Four independent layers
| Layer | What it measures | What it does NOT mean |
|---|---|---|
| ML model score | Similarity to fraudulent postings in the 2012-2014 EMSCAD training data | Not a verified probability that this job is a scam |
| Scam patterns | Context-aware rules with exact evidence text (`fakejob/patterns.py`) | A match is evidence, not proof |
| Contact / domain checks | Free e-mail, look-alike domains, shortened or low-trust links (offline) | No website, LinkedIn or registry lookup is done, so a company is never shown as "verified" |
| Information completeness | How many key details are present (weights below) | Complete is not automatically genuine; incomplete is not automatically fake |

## Scam risk (0-100 %)
`R = 1 - (1 - p1)(1 - p2)...` over the **distinct evidence families** found (a "noisy-OR").

* Strength of one finding: **high = 0.60**, **medium = 0.25**, **low = 0.07**.
* **Duplicates:** findings of the same family (for example `internship_fee`, `advance_fee`, `security_deposit`, all "fee")
  count once, by their strongest member. The others are listed but marked "not counted twice".
* **Conflicting evidence:** nothing cancels evidence out. A sentence such as "we never ask for a registration fee" is
  recognised as *negated* and is simply not counted (it is shown under "Phrases that were NOT counted").
* **ML factor** (one factor only): model score >= 0.90 -> 0.60; >= max(threshold, 0.75) -> 0.45; >= threshold -> 0.30;
  >= 0.35 -> 0.10; else 0. If the text has fewer than 20 words the factor is capped at 0.10, because the model is unreliable
  on a few words and must not raise an alarm alone.
* **Missing information** does not add risk. It only affects completeness and can lead to "Insufficient information".

## Verdict
1. `R >= 0.60` -> **HIGH RISK** (any single high-severity finding reaches 0.60)
2. `R >= 0.24` -> **SUSPICIOUS** (one medium finding or a moderate model alert)
3. completeness `< 45 %` -> **INSUFFICIENT INFORMATION** (shown with the list of missing details; never "low risk")
4. otherwise -> **LIKELY LEGITIMATE** ("no scam indicators found", never "verified")

Guarantees (enforced by `tests/test_analysis.py::check_invariants`): the score equals the noisy-OR of the counted factors;
every counted factor has evidence; HIGH/SUSPICIOUS always come with at least one stated reason; LIKELY LEGITIMATE never
coexists with a high or medium finding.

## Information completeness (weights, total 10)
Job title 1 · company identity 2 · responsibilities 2 · skills / qualifications 1.5 · salary 0.5 · location / work mode 0.5 ·
employment type 0.5 · how to apply 1 · official contact 1.

## Context rules used by the pattern engine
* **Negation** ("never", "no", "not required", "free of charge", "waived") in the same clause, before or after the phrase.
* **Employer pays** ("we will cover / reimburse the visa fee", "fee is reimbursed").
* **Scam warnings** ("beware of fake agencies that ask for a fee") unless the sentence also makes a demand.
* **Request context** for sensitive data (a "send / share / provide ..." verb nearby) and **contact context** for WhatsApp / Telegram.
* "Paid internship" or "paid training" is good news and is not a fee.

## Pattern catalogue
| Code | Severity | Family (counted once) | Category | Scam type |
|---|---|---|---|---|
| `internship_fee` | high | fee | Payment requests | Fake internship / training-fee scam |
| `security_deposit` | high | fee | Payment requests | Registration / advance-fee scam |
| `advance_fee` | high | fee | Payment requests | Registration / advance-fee scam |
| `payment_channel` | high | fee | Payment requests | Registration / advance-fee scam |
| `equipment_purchase` | high | purchase | Payment requests | Equipment-purchase / cheque scam |
| `credential_request` | high | sensitive | Sensitive data requests | Identity theft / bank-data collection |
| `bank_details_request` | high | sensitive | Sensitive data requests | Identity theft / bank-data collection |
| `id_document_request` | medium | sensitive | Sensitive data requests | Identity theft / bank-data collection |
| `guaranteed_job` | medium | guarantee | Recruitment process | Guaranteed placement scam |
| `overseas_offer` | low | overseas | Recruitment process | Fake overseas job / visa scam |
| `govt_job_scam` | medium | govt | Recruitment process | Fake government job scam |
| `urgency` | low | pressure | Recruitment process | Pressure tactics |
| `guaranteed_income` | high | pay | Salary & offer claims | Unrealistic-salary / work-from-home scam |
| `unlimited_earning` | low | pay | Salary & offer claims | Unrealistic-salary / work-from-home scam |
| `unrealistic_pay` | medium | pay | Salary & offer claims | Unrealistic-salary / work-from-home scam |
| `easy_money_work` | low | work | Salary & offer claims | Unrealistic-salary / work-from-home scam |
| `no_experience` | low | noexp | Salary & offer claims | Unrealistic-salary / work-from-home scam |
| `chat_app` | medium | chat | Contact methods | WhatsApp / Telegram recruitment scam |
| `personal_email` | medium | email | Contact methods | Fake recruiter contact |
| `url_shortener` | medium | link | Suspicious links | Suspicious link |
| `low_trust_domain` | medium | link | Suspicious links | Suspicious link |
| `form_link` | low | link | Suspicious links | Data-collection form |

Additional findings from the contact layer: `impersonation_domain` (high), `brand_free_email` (medium).

## What was validated, and what was not
* Rules were adjusted after inspecting false alarms on the real EMSCAD test postings, then re-checked on the training split that
  was never inspected: only 10 of 12,278 legitimate training postings (0.08 %) carried any high-severity pattern.
* EMSCAD contains almost no fee / WhatsApp scams, so the **recall** of these rules on real-world scams is **not measured**.
* Run `python -m fakejob evaluate` to see how the final verdicts behave on the held-out test postings with your own model.
