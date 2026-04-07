"""
logger.py
---------
Centralized logging configuration using loguru.
Import and call setup_logger() at the start of each script.
"""

import sys
from loguru import logger
from pathlib import Path


def setup_logger(log_file: str = "logs/training.log", level: str = "INFO"):
    """
    Configure loguru with console + file output.
    Creates the log directory if needed.
    """
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logger.remove()  # Remove default handler

    # Pretty console output
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
        level=level,
    )

    # File output (rotates at 10 MB)
    logger.add(
        log_file,
        rotation="10 MB",
        retention="7 days",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )

    return logger
