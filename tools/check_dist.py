"""Check the sdist and a clean wheel installation. Run from the repository root."""

import os
import subprocess
import sys
import tarfile
import tempfile
import venv
from pathlib import Path


def check_dist(workdir):
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", workdir], check=True
    )
    (sdist,) = workdir.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        root = sdist.name.removesuffix(".tar.gz")
        for doc in ("CONTRIBUTING.md", "ROADMAP.md", "docs/STATUS.md"):
            if not archive.getmember(f"{root}/{doc}").isfile():
                raise RuntimeError(f"Expected a file in the sdist: {doc}")

    (wheel,) = workdir.glob("*.whl")
    env = workdir / "smoke"
    venv.create(env, with_pip=True)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([python, "-m", "pip", "install", wheel], cwd=workdir, check=True)
    subprocess.run(
        [
            python, "-I", "-c",
            "import math; from onhawkes import OnlineHawkesEstimator; "
            "value = OnlineHawkesEstimator(0.1, 0.5, 3.0).update(1.0); "
            "assert math.isclose(value, 0.6, rel_tol=1e-12), value",
        ],
        cwd=workdir,
        check=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_dist(Path(tmp))
