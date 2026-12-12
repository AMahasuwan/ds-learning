"""Session-wide test settings.

DSLEARN_NO_PROGRESS=1 is set before any test runs, so every notebook kernel started by the tests
inherits it and the grader never writes to the learner's progress/progress.json.
Grader unit tests that check recording clear it and point DSLEARN_PROGRESS at a temp file.
"""
import os

os.environ["DSLEARN_NO_PROGRESS"] = "1"
