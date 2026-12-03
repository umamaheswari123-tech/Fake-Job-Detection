# Design goals

These are the rules the project was built to, and what the tests enforce.

1. **Never crash, never overload the laptop** - single process by default (`n_jobs=1`), capped TF-IDF vocabulary, input-size limits,
   chunked batch prediction, atomic file writes, bounded regex work on hostile input, and a clear message for every user-facing failure.
2. **Windows-safe** - `pathlib` everywhere, UTF-8 file I/O, ASCII-only console output, waitress instead of gunicorn, `.bat` helpers.
3. **Truthful** - no fake metrics. Synthetic demo data is always labelled; real metrics come only from the real dataset; limits are
   stated in the README and in the app. "Likely legitimate" never means "verified".
4. **Consistent and explainable** - one scoring function (`fakejob/analysis.py`); the score, flags, verdict and advice come from the same
   factor list. Every flag shows its evidence, and phrases that were deliberately not counted are shown too.
5. **Safe with untrusted text** - posting text is escaped before it is rendered; API input is validated and rate limited;
   each visitor sees only their own history.
6. **Tested** - pytest for every module, the API, the CLI and the UI (including hostile input), plus CI and a lint job.

See `docs/SCORING_METHOD.md` for the scoring rules and the README for results and known limitations.
