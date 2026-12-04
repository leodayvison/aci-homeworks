import os
import sys
import pandas as pd
import matplotlib
if not os.environ.get("DISPLAY") and sys.platform != "win32":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

try:
    from q1 import run_linear
    from q2 import run_nonlinear
except ImportError:
    from hw3.q1 import run_linear
    from hw3.q2 import run_nonlinear

print("-> Q1: MODELO LINEAR (LDA)")
res_lin = run_linear()

print("-> Q2: MODELOS NÃO LINEARES")
res_nl = run_nonlinear()

print("\n" + "-> Q3: COMPARAÇÃO LINEAR x NÃO LINEAR")
results = {**res_lin, **res_nl}
tab = pd.DataFrame(results).T[["acc", "sens", "spec", "prec"]].astype(float)
tab.columns = ["Acurácia", "Sensibilidade", "Especificidade", "Precisão"]
tab["Tipo"] = ["Linear" if n in res_lin else "Não linear" for n in tab.index]
with pd.option_context('display.width', 120, 'display.max_columns', None):
    print(tab.round(4))

# Matrizes de confusão individuais (uma figura por modelo)
out_dir = os.path.dirname(os.path.abspath(__file__))
print()
for name, r in results.items():
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(r["cm"], display_labels=["Ruim", "Bom"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nacc={r['acc']:.3f}")
    fig.tight_layout()
    slug = name.lower().replace("-", "").replace(" ", "_")
    out = os.path.join(out_dir, f"matriz_confusao_{slug}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Figura salva em: {out}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)

if matplotlib.get_backend().lower() != "agg":
    plt.show()
