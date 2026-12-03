"""Command line entry point:  python -m fakejob <doctor|train|evaluate|predict|api|app>

Heavy libraries are imported only by the command that needs them, so `doctor` still works
(and explains the fix) even when the environment is broken.
"""
from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
from pathlib import Path

INSTALL_HINT = "A required package is missing or broken ({err}).\nRun:  pip install -r requirements.txt   (then: python -m fakejob doctor)"


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fakejob", description="Fake Job Posting Detection System")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check the environment, dataset and model")

    p_train = sub.add_parser("train", help="train and evaluate the model")
    p_train.add_argument("--data", default=None, help="path to fake_job_postings.csv")
    p_train.add_argument("--synthetic", action="store_true", help="use generated demo data (metrics are NOT real)")
    p_train.add_argument("--n-synthetic", type=int, default=4000)
    p_train.add_argument("--models", default="lr,nb,svm", help="comma list from: lr,nb,svm,rf (rf is slower / heavier)")
    p_train.add_argument("--quick", action="store_true", help="fast mode: Logistic Regression only, 3-fold CV")
    p_train.add_argument("--tune", action="store_true", help="small grid search on the selected model")
    p_train.add_argument("--no-cache", action="store_true", help="do not cache processed features")
    p_train.add_argument("--out-dir", default=None)

    p_eval = sub.add_parser("evaluate", help="how the final verdicts behave on the real held-out test postings")
    p_eval.add_argument("--data", default=None, help="path to fake_job_postings.csv")

    p_pred = sub.add_parser("predict", help="score one job posting")
    p_pred.add_argument("--title", default="")
    p_pred.add_argument("--description", default="", help="job description text")
    p_pred.add_argument("--file", default=None, help="read the description from a UTF-8 text file instead")
    p_pred.add_argument("--company-profile", default="")
    p_pred.add_argument("--requirements", default="")

    p_api = sub.add_parser("api", help="start the REST API")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_app = sub.add_parser("app", help="start the Streamlit web app")
    p_app.add_argument("--port", type=int, default=8501)
    return parser


def main(argv=None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "doctor":
            from . import doctor
            return doctor.main()

        from .logging_setup import setup_logging
        setup_logging()
        if args.cmd == "train":
            from . import config, train
            args.out_dir = args.out_dir or str(config.MODEL_DIR)
            train.run_from_args(args)
        elif args.cmd == "evaluate":
            from . import evaluate
            print(evaluate.run(args.data))
        elif args.cmd == "predict":
            from . import predict
            predict.run(args)
        elif args.cmd == "api":
            from . import api
            api.serve(args.host, args.port)
        elif args.cmd == "app":
            script = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(script),
                                    "--server.port", str(args.port)])
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except ImportError as exc:
        print(f"\nERROR: {INSTALL_HINT.format(err=exc)}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
