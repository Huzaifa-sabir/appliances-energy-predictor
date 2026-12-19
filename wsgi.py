"""
WSGI entry point for hosting the Flask app (for example on PythonAnywhere).

On PythonAnywhere you paste the same 4 lines into the "WSGI configuration file"
shown on the Web tab (see README.md), changing only the path.
"""
import os
import sys

path = os.path.dirname(os.path.abspath(__file__))
if path not in sys.path:
    sys.path.insert(0, path)

from app import app as application  # noqa: E402
