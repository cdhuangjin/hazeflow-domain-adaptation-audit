from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
values = json.loads((root / "figure2_values.json").read_text(encoding="utf-8"))
weights = ["0.0", "0.1", "0.5", "1.0"]
plt.rcParams["pdf.fonttype"] = 42
fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
for split, label, marker in [("val", "NH20 internal validation (10)", "o"),
                             ("test", "NH20 test (5)", "s"),
                             ("nh21", "NH21 subset (5)", "^")]:
    ax.errorbar(range(4), [values[split][w]["mean"] for w in weights],
                yerr=[values[split][w]["sample_sd"] for w in weights],
                marker=marker, capsize=3, label=label)
ax.set_xticks(range(4), weights)
ax.set_xlabel("Teacher-output MSE coefficient")
ax.set_ylabel("Mean image PSNR (dB)")
ax.set_title("Teacher-output weight ablation at 256 × 256")
ax.grid(alpha=.2)
ax.legend(fontsize=8)
# The explanation of error bars and explored subsets is in the LaTeX caption.
fig.savefig(root / "weight_ablation_psnr.pdf", bbox_inches="tight")
plt.close(fig)
