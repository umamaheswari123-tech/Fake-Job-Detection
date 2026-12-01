"""Idempotent logging setup (console + rotating file; file logging is optional if folder is read-only)."""
import logging
from logging.handlers import RotatingFileHandler

from . import config

_CONFIGURED = False


class SafeRotatingFileHandler(RotatingFileHandler):
    """On Windows, two processes (API + Streamlit) sharing one log file can make rotation fail.
    Never let a logging problem crash the app: skip the rotation and keep writing."""

    def doRollover(self):
        try:
            super().doRollover()
        except OSError:
            if self.stream is None:
                self.stream = self._open()


def setup_logging(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    logger = logging.getLogger("fakejob")
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = SafeRotatingFileHandler(config.LOG_DIR / "app.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        logger.warning("File logging disabled (cannot write to %s)", config.LOG_DIR)
    logger.propagate = False
    _CONFIGURED = True
