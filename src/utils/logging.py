"""Small logging setup helper."""

from __future__ import annotations

import logging


def get_logger(name: str = "sar-drift-lbebm") -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return logging.getLogger(name)

