from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents)
    path.chmod(0o755)


def test_start_script_exits_nonzero_and_cleans_up_when_cortex_dies(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    workspace_root = tmp_path / "workspace"
    (workspace_root / "trio-core").mkdir(parents=True)
    (workspace_root / "trio-cortex").mkdir(parents=True)

    _write_executable(
        bin_dir / "nohup",
        "#!/usr/bin/env bash\n"
        "\"$@\"\n",
    )
    _write_executable(
        bin_dir / "pkill",
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$TEST_PKILL_LOG\"\n"
        "exit 0\n",
    )
    _write_executable(
        bin_dir / "curl",
        "#!/usr/bin/env bash\n"
        "case \"$*\" in\n"
        "  *11565/health*) printf '{\"status\":\"ok\"}\\n'; exit 0 ;;\n"
        "  *8000/health*) exit 7 ;;\n"
        "esac\n"
        "exit 7\n",
    )
    _write_executable(
        bin_dir / "sleep",
        "#!/usr/bin/env bash\n"
        "python3 -c 'import sys, time; time.sleep(float(sys.argv[1]))' \"$1\"\n",
    )
    _write_executable(
        bin_dir / "fake-python",
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"-m\" ] && [ \"$2\" = \"api.server\" ]; then\n"
        "  printf '%s\\n' \"ERROR: [Errno 98] error while attempting to bind on address ('0.0.0.0', 8000): address already in use\" > \"$CORTEX_LOG_FILE\"\n"
        "  exit 1\n"
        "fi\n"
        "sleep 5\n",
    )

    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": "postgresql://example",
            "PATH": f"{bin_dir}:{env['PATH']}",
            "PYTHON_BIN": str(bin_dir / "fake-python"),
            "WORKSPACE_ROOT": str(workspace_root),
            "CORTEX_LOG_FILE": str(logs_dir / "cortex.log"),
            "TEST_PKILL_LOG": str(logs_dir / "pkill.log"),
            "STARTUP_WAIT_SECONDS": "0",
            "CORTEX_HEALTH_TIMEOUT_SECONDS": "0.2",
            "CORTEX_HEALTH_POLL_SECONDS": "0.05",
            "CORTEX_HEALTH_REQUEST_TIMEOUT_SECONDS": "0.05",
        }
    )

    result = subprocess.run(
        ["bash", "deploy/start.sh"],
        cwd=Path(__file__).resolve().parent.parent,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "address already in use" in result.stdout
    assert "pipeline_unified" in (logs_dir / "pkill.log").read_text()
