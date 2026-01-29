"""Clean, professional logging utilities."""

import logging


def log_section(logger: logging.Logger, title: str) -> None:
    """Log a section header in a clean, professional format."""
    logger.info("")
    logger.info(f"{'─' * 80}")
    logger.info(f"  {title}")
    logger.info(f"{'─' * 80}")


def log_subsection(logger: logging.Logger, title: str) -> None:
    """Log a subsection header."""
    logger.info("")
    logger.info(title)
