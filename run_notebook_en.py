#!/usr/bin/env python3
"""
Minimal notebook executor: runs every code cell of analysis_en.ipynb in a single
shared namespace and embeds outputs (stdout, DataFrame HTML, matplotlib PNGs)
back into the notebook JSON. No Jupyter stack required.
"""
import json
import os
import sys
import io
import base64
import traceback
import contextlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NB_PATH = "/sessions/compassionate-wizardly-planck/mnt/ISFA_project/PATP/final/analysis_en.ipynb"
ROOT = "/sessions/compassionate-wizardly-planck/mnt/ISFA_project/PATP/final"

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def fig_to_png_b64(fig):
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    except Exception:
        return None
    return base64.b64encode(buf.getvalue()).decode("ascii")


def df_to_html(obj):
    try:
        import pandas as pd
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            if isinstance(obj, pd.Series):
                obj = obj.to_frame()
            return obj.to_html(max_rows=50, max_cols=30, notebook=True)
    except Exception:
        pass
    return None


# ------------------------------------------------------------------
# Per-cell accumulators (reset before each cell)
# ------------------------------------------------------------------
current_outputs = []  # list of (kind, payload)


def _record_image_from_current_figs():
    nums = plt.get_fignums()
    for n in nums:
        fig = plt.figure(n)
        if not fig.axes and not fig.get_children():
            plt.close(fig)
            continue
        b64 = fig_to_png_b64(fig)
        if b64:
            current_outputs.append(("image", b64))
        plt.close(fig)


def my_display(*objs, **kwargs):
    for obj in objs:
        html = df_to_html(obj)
        if html is not None:
            current_outputs.append(("html", html))
        else:
            try:
                txt = repr(obj)
                current_outputs.append(("text", txt + "\n"))
            except Exception:
                pass


def my_show(*args, **kwargs):
    _record_image_from_current_figs()


# Monkey-patch plt.show
plt.show = my_show


# ------------------------------------------------------------------
# Load notebook
# ------------------------------------------------------------------
with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

globals_dict = {
    "__name__": "__main__",
    "__file__": os.path.join(ROOT, "analysis_en.ipynb"),
    "display": my_display,
}

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

code_executed = 0
cells_with_stdout = 0
cells_with_images = 0
cells_with_errors = 0
errors = []

PROJECT_DIR = os.path.dirname(ROOT)  # .../PATP

code_idx = 0
for cell_i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    code_idx += 1
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(src)

    # Patch the hard-coded Mac path in cell 1 so ROOT/PROJECT resolve correctly
    src = src.replace('"/Users/ktmac/Documents/ISFA_project/PATP/final"', f'"{ROOT}"')

    # Strip ipython magics (% and !) lines — they cannot be exec'd
    filtered_lines = []
    for line in src.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            continue
        filtered_lines.append(line)
    filtered_src = "\n".join(filtered_lines)

    current_outputs.clear()
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    err_output = None

    try:
        compiled = compile(filtered_src, f"<cell-{code_idx}>", "exec")
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            exec(compiled, globals_dict)
        _record_image_from_current_figs()
    except BaseException as e:
        tb = traceback.format_exc()
        err_output = (type(e).__name__, str(e), tb)
        _record_image_from_current_figs()
        cells_with_errors += 1
        if len(errors) < 10:
            errors.append((code_idx, f"{type(e).__name__}: {str(e)[:200]}"))

    outputs = []
    stdout_text = stdout_buf.getvalue()
    stderr_text = stderr_buf.getvalue()

    if stdout_text:
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": stdout_text.splitlines(keepends=True),
        })
        cells_with_stdout += 1
    if stderr_text:
        outputs.append({
            "output_type": "stream",
            "name": "stderr",
            "text": stderr_text.splitlines(keepends=True),
        })

    has_image = False
    for kind, payload in current_outputs:
        if kind == "text":
            outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": payload.splitlines(keepends=True),
            })
        elif kind == "html":
            outputs.append({
                "output_type": "display_data",
                "data": {"text/html": payload.splitlines(keepends=True)},
                "metadata": {},
            })
        elif kind == "image":
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": payload},
                "metadata": {},
            })
            has_image = True
    if has_image:
        cells_with_images += 1

    if err_output is not None:
        etype, evalue, tb = err_output
        outputs.append({
            "output_type": "error",
            "ename": etype,
            "evalue": evalue,
            "traceback": tb.splitlines(),
        })

    cell["outputs"] = outputs
    cell["execution_count"] = code_idx
    code_executed += 1
    print(f"[cell {code_idx:02d}/44] stdout={bool(stdout_text)} imgs={has_image} err={err_output is not None}",
          flush=True)

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

size = os.path.getsize(NB_PATH)

print("")
print("===== SUMMARY =====")
print(f"code cells executed : {code_executed}")
print(f"cells with stdout   : {cells_with_stdout}")
print(f"cells with images   : {cells_with_images}")
print(f"cells with errors   : {cells_with_errors}")
for idx, msg in errors[:3]:
    print(f"  err cell {idx}: {msg}")
print(f"notebook size bytes : {size}")
