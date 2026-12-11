"""Initialize Django's test database when pytest collects Django TestCases."""
from __future__ import annotations

import os
import sys


def pytest_sessionstart(session):
    backend_dir = os.path.join(os.path.dirname(__file__), "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

    import django
    from django.test.runner import DiscoverRunner

    django.setup()
    runner = DiscoverRunner(verbosity=0)
    runner.setup_test_environment()
    old_config = runner.setup_databases()
    session.config._crop_django_runner = runner
    session.config._crop_django_old_config = old_config


def pytest_sessionfinish(session, exitstatus):
    runner = getattr(session.config, "_crop_django_runner", None)
    if runner is not None:
        runner.teardown_databases(session.config._crop_django_old_config)
        runner.teardown_test_environment()
