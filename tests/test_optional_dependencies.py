import subprocess
import sys


def test_task_utils_import_without_niquests():
    # The base package installs niquests only with the inference/server extras.
    code = "import sys; sys.modules['niquests'] = None; import llm_bot.tasks.llm_utils"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
