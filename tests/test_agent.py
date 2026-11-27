"""Exercise Hermes in separate processes because it owns process-global profile state."""

import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class Engine(unittest.TestCase):
    def isolated(self, code):
        with TemporaryDirectory() as home:
            env = dict(os.environ, HERMES_HOME=home + "/hermes", EMBODIED_HOME=home)
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(
                result.returncode, 0, (result.stdout + result.stderr)[-3500:]
            )

    def test_general_and_fake_agent(self):
        self.isolated("""
from embodied.demo import run_agent_demo
assert run_agent_demo()["response"] == "Hermes offline demo complete."
assert run_agent_demo(True)["tool_results"]
""")

    def test_provider_switch_and_session_history(self):
        self.isolated("""
from embodied.agent import run
from embodied.demo import fixture
from uuid import uuid4
session=uuid4().hex
for mode,prompt in [("chat_completions","first-turn-marker"),("codex_responses","continue")]:
    with fixture() as (url,requests):
        result=run(prompt,"fixture",session,"custom",url,mode,"local-fixture")
        assert result.get("final_response")=="Hermes offline demo complete.",result.get("final_response")
        assert "first-turn-marker" in str(requests), "missing previous session turn"
""")
