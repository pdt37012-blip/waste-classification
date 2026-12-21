"""Print exact metrics tables from saved experiment JSONs and polish figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.experiments.common import EXP_RESULTS_DIR, PALETTE, setup_matplotlib_style


def main() -> None:
    setup_matplotlib_style()
    cc_dir = EXP_RESULTS_DIR / "confusing_and_calibration"
    d = json.loads((cc_dir / "confusing_and_calibration_results.json").read_text(encoding="utf-8"))

    print("=== CLEAN TEST + TEMP SCALING ===")
    for m in ["cbam_l3", "cbam_l4", "smm_l4"]:
        r = d["clean_test_eval"][m]
        raw, ts = r["raw"], r["temp_scaled"]
        print(
            f"{m:8s} | T={r['temperature']:.3f} | Acc={raw['top1_acc']*100:.2f}% | "
            f"ECE {raw['ece']:.4f}->{ts['ece']:.4f} | MCE {raw['mce']:.4f}->{ts['mce']:.4f} | "
            f"NLL {raw['nll']:.4f}->{ts['nll']:.4f} | Brier {raw['brier']:.4f}->{ts['brier']:.4f} | "
            f"Err90 {raw['errors_ge_90']}->{ts['errors_ge_90']} | Err99 {raw['errors_ge_99']}->{ts['errors_ge_99']}"
        )

    print("\n=== CONFUSING GROUPS (TOP-1 / TOP-2 / ERR>=99% RAW->TS) ===")
    for g in sorted(d["confusing_groups"]):
        if g == "G7_bg_only_mask_diagnostic":
            continue
        parts = [f"{g:26s}"]
        for m in ["cbam_l3", "cbam_l4", "smm_l4"]:
            rw = d["confusing_groups"][g][m]["raw"]
            ts = d["confusing_groups"][g][m]["temp_scaled"]
            parts.append(f"{m}: {rw['top1_acc']*100:5.2f}/{rw['top2_acc']*100:5.2f}% e99:{rw['errors_ge_99']}->{ts['errors_ge_99']}")
        print(" | ".join(parts))

    print("\n=== G6 EXTRA & G7 FLIP-TO-TRASH ===")
    for m in ["cbam_l3", "cbam_l4", "smm_l4"]:
        print(
            m,
            "G6:", {k: round(v, 4) for k, v in d["confusing_groups"]["G6_multi_object_collage"][m]["extra"].items()},
            "G7_orig->trash%:", round(d["confusing_groups"]["G7_bg_orig_white"][m]["extra"]["non_trash_flipped_to_trash_pct"], 2),
            "G7_swap->trash%:", round(d["confusing_groups"]["G7_counterfactual_bg_swap"][m]["extra"]["non_trash_flipped_to_trash_pct"], 2),
            "G7_bgonly->trash%:", round(d["confusing_groups"]["G7_bg_only_mask_diagnostic"][m]["predicted_as_trash_pct"], 2),
        )

    print("\n=== G8 OOD ===")
    for m in ["cbam_l3", "cbam_l4", "smm_l4"]:
        o = d["ood_detection"]["G8_ood_non_waste"][m]
        print(
            m,
            "raw:", {k: round(v, 4) for k, v in o["raw"].items()},
            "| TS:", {k: round(v, 4) for k, v in o["temp_scaled"].items()},
        )

    print("\n=== ROBUSTNESS CURVES ===")
    for sname, sdata in d["robustness_curves"].items():
        if sname == "vflip_accuracy_pct":
            print("  vflip:", {k: round(v, 2) for k, v in sdata.items()})
        else:
            print(f"  {sname}: vals={sdata['values']}")
            for m in ["cbam_l3", "cbam_l4", "smm_l4"]:
                print(f"    {m}: {[round(x, 2) for x in sdata['accuracy_pct'][m]]}")

    print("\n=== GRADCAM QUANT ===")
    print(json.dumps(d["gradcam_quantitative"], indent=2))

    # Re-render temperature_scaling_comparison.png with extra headroom
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4))
    m_ids = ["cbam_l3", "cbam_l4", "smm_l4"]
    m_lbls = ["CBAM (L3)", "CBAM (L4)", "SMM (L4)"]
    xm = np.arange(3)
    for ax, (metric, title) in zip(
        axes,
        [
            ("ece", "15-bin ECE (thấp hơn = tốt hơn)"),
            ("mce", "MCE (thấp hơn = tốt hơn)"),
            ("errors_ge_99", "Số ca sai tự tin ≥99% (Test N=3.413)"),
        ],
    ):
        raw_v = [d["clean_test_eval"][m]["raw"][metric] for m in m_ids]
        ts_v = [d["clean_test_eval"][m]["temp_scaled"][metric] for m in m_ids]
        ax.bar(xm - 0.18, raw_v, 0.34, label="Trước TS (T=1.0)", color=PALETTE["red"], alpha=0.82)
        ax.bar(xm + 0.18, ts_v, 0.34, label="Sau Temp. Scaling", color=PALETTE["green"], alpha=0.88)
        ymax = max(max(raw_v), max(ts_v))
        ax.set_ylim(0, ymax * 1.36)
        for i in range(3):
            txt_r = f"{raw_v[i]:.3f}" if metric != "errors_ge_99" else f"{int(raw_v[i])}"
            txt_t = f"{ts_v[i]:.3f}" if metric != "errors_ge_99" else f"{int(ts_v[i])}"
            ax.text(xm[i] - 0.18, raw_v[i] + ymax * 0.025, txt_r, ha="center", va="bottom", fontsize=8.2, fontweight="bold")
            ax.text(xm[i] + 0.18, ts_v[i] + ymax * 0.025, txt_t, ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_xticks(xm)
        ax.set_xticklabels(m_lbls)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.95)
    fig.suptitle("Hiệu quả Temperature Scaling (khớp T* trên Val Stage 2) đánh giá trên Test (N=3.413)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(cc_dir / "temperature_scaling_comparison.png")
    plt.close(fig)
    print("\nPolished temperature_scaling_comparison.png!")


if __name__ == "__main__":
    main()
