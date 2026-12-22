"""
Executes the DeepFER notebook cells top-to-bottom in one Python namespace and writes a real
.ipynb with every output (text, tables, figures) embedded. Figures are also saved as PNG for the report.
"""
import base64, contextlib, io, json, os, sys, traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_NB = sys.argv[1]
FIG_DIR = sys.argv[2]
os.makedirs(FIG_DIR, exist_ok=True)
from notebook_cells import CELLS

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "cells": []}
ns = {}
outputs = []
fig_counter = [0]
current_tag = [""]


def _show(*a, **k):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        fig_counter[0] += 1
        name = f"{FIG_DIR}/fig{fig_counter[0]:02d}_{current_tag[0]}.png"
        open(name, "wb").write(buf.getvalue())
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(buf.getvalue()).decode(),
                                 "text/plain": ["<Figure>"]}})
    plt.close("all")


def _display(obj):
    data = {"text/plain": str(obj).splitlines(True)}
    if hasattr(obj, "to_html"):
        data["text/html"] = obj.to_html(float_format=lambda v: f"{v:.4f}").splitlines(True)
    outputs.append({"output_type": "display_data", "metadata": {}, "data": data})


plt.show = _show
ns["display"] = _display
exec_count = 0
for kind, src, *tag in CELLS:
    src = src.strip("\n")
    if kind == "md":
        nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)})
        continue
    exec_count += 1
    current_tag[0] = tag[0] if tag else f"cell{exec_count}"
    outputs = []
    buf = io.StringIO()
    print(f"--- executing cell {exec_count} ({current_tag[0]})", file=sys.stderr, flush=True)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {exec_count}>", "exec"), ns)
            if plt.get_fignums():
                _show()
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        raise
    text = buf.getvalue()
    outs = []
    if text:
        outs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(True)})
    outs += outputs
    nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": exec_count,
                        "source": src.splitlines(True), "outputs": outs})

json.dump(nb, open(OUT_NB, "w"), indent=1)
print("notebook written", OUT_NB, "cells", len(nb["cells"]), file=sys.stderr)
