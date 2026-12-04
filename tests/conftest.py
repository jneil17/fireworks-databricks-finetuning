"""Unit tests: pure logic only. No network, no Spark, no Databricks workspace.

src/fwdbx.py reads its settings when imported, so a placeholder schema is set here first. Spark and the Databricks
SDK are only imported inside the functions that need them; tests that touch those functions pass fakes.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("FT_SCHEMA", "main.fireworks_ft")
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
