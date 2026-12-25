"""Fail the run in CI if tests were skipped, so that a missing package cannot hide a whole module.

The live test is the one exception: it needs a real model and a key.
"""
import os

skipped = []


def pytest_runtest_logreport(report):
    if report.skipped and "test_live" not in report.nodeid:
        skipped.append(report.nodeid)


def pytest_collectreport(report):
    if report.skipped:
        skipped.append(report.nodeid)


def pytest_sessionfinish(session):
    if os.environ.get("CI") and skipped and session.exitstatus == 0:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("CI") and skipped:
        terminalreporter.write_line(f"FAILED: skipped tests are not allowed in CI: {', '.join(skipped)}", red=True)
