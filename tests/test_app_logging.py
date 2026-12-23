from __future__ import annotations

import logging

from api.config import Settings
from api.main import create_app


def test_rag_application_info_logs_are_emitted_to_stderr(capsys):
    create_app(settings=Settings(QA_MODE="mock"))

    diagnostic_logger = logging.getLogger("api.services.supabase_rag")
    assert diagnostic_logger.getEffectiveLevel() == logging.INFO

    diagnostic_logger.info("safe diagnostic startup test")

    assert "safe diagnostic startup test" in capsys.readouterr().err
