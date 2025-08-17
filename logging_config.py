"""
logging_config.py - centralized logging configuration

Provides:
 - setup_logging(log_dir, console_level)
 - get_logger(name)
 - installs an excepthook to log uncaught exceptions
"""

import logging
import logging.handlers
import os
import sys
import json
from typing import Optional

LOG = logging.getLogger("logging_config")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        # produce a simple JSON line with key fields
        payload = {
            "time": self.formatTime(record, self.datefmt),
            "name": record.name,
            "level": record.levelname,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(log_dir: str = "runs/logs", console_level: str = "INFO", filename: str = "app.log"):
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, console_level.upper(), logging.INFO))

    # Console handler (colored or plain)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, console_level.upper(), logging.INFO))
    console_fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    ch.setFormatter(console_fmt)
    root.addHandler(ch)

    # Rotating file handler
    fh = logging.handlers.RotatingFileHandler(os.path.join(log_dir, filename), maxBytes=10_000_000, backupCount=5)
    fh.setLevel(logging.DEBUG)
    # Use JSON formatter for file logs for easier parsing in logging systems
    fh.setFormatter(JsonFormatter())
    root.addHandler(fh)

    # install global exception hook to log uncaught exceptions
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            # default handler
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        root.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))

    sys.excepthook = handle_exception
    LOG.info("Logging configured. Console level=%s; file=%s", console_level, os.path.join(log_dir, filename))


def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(name or __name__)
