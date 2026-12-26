"""Build a single self-contained Kaggle notebook that embeds the code (base64 zip).

Run locally:  python kaggle/build_notebook.py  ->  kaggle/cv_iqa_run.ipynb
"""
import base64
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
PYIQA_VERSION = sys.argv[1] if len(sys.argv) > 1 else "0.1.15"
EXTRA_ARGS = sys.argv[2] if len(sys.argv) > 2 else ""
OUT = os.path.join(ROOT, "kaggle", sys.argv[3] if len(sys.argv) > 3 else "cv_iqa_run.ipynb")
SCRIPT = sys.argv[4] if len(sys.argv) > 4 else "run_all.py"
RESULTS = "results_val" if SCRIPT == "run_val.py" else "results"


def code_zip_b64():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(SRC):
            if "__pycache__" in dp:
                continue
            for f in fs:
                if f.endswith((".py", ".json")):
                    full = os.path.join(dp, f)
                    z.write(full, os.path.relpath(full, SRC))
    return base64.b64encode(buf.getvalue()).decode()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


cells = [
    cell("# CV-IQA: imperfect-reference FR-IQA experiments\n"
         "Settings needed (right panel): **Accelerator = GPU T4 x2**, **Internet = On**.\n"
         "Then click **Save Version -> Save & Run All (Commit)**. Everything else is automatic "
         "(downloads ~11 GB of datasets from HuggingFace, verifies them, runs all experiments). "
         "Expected time: 2-3 hours (about 1 hour if a previous run's output is attached as Input - it resumes). "
         "When finished, download `results.zip` and `cache.zip` from the Output tab.",
         "markdown"),
    cell("import subprocess, sys\n"
         "print(subprocess.run('nvidia-smi; df -h /tmp /kaggle/working', shell=True, capture_output=True, text=True).stdout)"),
    cell(f"!pip install -q pyiqa=={PYIQA_VERSION} 2>&1 | tail -n 3\n"
         "import torch, pyiqa\n"
         "print('torch', torch.__version__, 'pyiqa', pyiqa.__version__, 'cuda', torch.cuda.is_available())\n"
         "assert torch.cuda.is_available(), 'GPU is OFF: Settings -> Accelerator -> GPU T4 x2'"),
    cell("import base64, io, zipfile, os\n"
         f"CODE = '{code_zip_b64()}'\n"
         "os.makedirs('/kaggle/working/code', exist_ok=True)\n"
         "zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall('/kaggle/working/code')\n"
         "print(sorted(os.listdir('/kaggle/working/code')))"),
    cell("import subprocess, sys\n"
         f"cmd = [sys.executable, '-u', '/kaggle/working/code/{SCRIPT}', '--work', '/kaggle/working', "
         f"'--data', '/tmp/iqa_data'] + {EXTRA_ARGS.split()!r}\n"
         "p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
         "for line in p.stdout: print(line, end='')\n"
         "p.wait(); print('exit code', p.returncode)\n"
         "print('PIPELINE OK' if p.returncode == 0 else 'PIPELINE FAILED - outputs so far are still zipped below')"),
    cell("import shutil, os\n"
         f"shutil.make_archive('/kaggle/working/{RESULTS}', 'zip', '/kaggle/working/{RESULTS}')\n"
         "if os.path.isdir('/kaggle/working/cache'):\n"
         "    shutil.make_archive('/kaggle/working/cache', 'zip', '/kaggle/working/cache')\n"
         "    shutil.rmtree('/kaggle/working/cache')\n"
         "shutil.rmtree('/kaggle/working/code', ignore_errors=True)\n"
         "for f in os.listdir('/kaggle/working'):\n"
         "    p = os.path.join('/kaggle/working', f)\n"
         "    print(f, round(os.path.getsize(p)/1e6, 1) if os.path.isfile(p) else 'dir', 'MB')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), indent=1)
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
