import subprocess
from pathlib import Path

folder = Path(__file__).resolve().parent

subprocess.run([
    "/opt/anaconda3/envs/queueproject/bin/python",
    "-m",
    "streamlit",
    "run",
    str(folder / "app.py")
], cwd=folder)


