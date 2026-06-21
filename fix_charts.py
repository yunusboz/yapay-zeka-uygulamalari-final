"""
Grafik Düzeltme Scripti
========================
Mevcut comparison_results.csv dosyasını kullanarak grafikler üretir.

Kullanım:
    python fix_charts.py

Çıktılar (results/ klasörüne):
    - wer_comparison_clean.png       → Ana karşılaştırma (4 panel)
    - wer_distribution_clean.png     → Sınırlandırılmış histogram
    - improvement_breakdown.png      → İyileşen/kötüleşen/aynı dağılımı
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path("./results")
CSV_PATH = RESULTS_DIR / "comparison_results.csv"

# Renk paleti
COLOR_BASELINE = "#e74c3c"   # kırmızı
COLOR_FINETUNED = "#2ecc71"  # yeşil
COLOR_NEUTRAL = "#95a5a6"    # gri


def veri_yukle():
    """CSV'yi yükle ve WER/CER'i yüzdeye çevir."""
    if not CSV_PATH.exists():
        print(f"❌ {CSV_PATH} bulunamadı!")
        return None

    df = pd.read_csv(CSV_PATH)
    # WER/CER'leri yüzdeye çevir
    df["baseline_wer_pct"] = df["baseline_wer"] * 100
    df["finetuned_wer_pct"] = df["finetuned_wer"] * 100
    df["baseline_cer_pct"] = df["baseline_cer"] * 100
    df["finetuned_cer_pct"] = df["finetuned_cer"] * 100
    return df


def ana_karsilastirma_grafigi(df):
    """4 panelli ana karşılaştırma grafiği."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Panel 1: Ortalama WER/CER bar grafiği ---
    metrikler = ["WER", "CER"]
    baseline_vals = [df["baseline_wer_pct"].mean(), df["baseline_cer_pct"].mean()]
    finetuned_vals = [df["finetuned_wer_pct"].mean(), df["finetuned_cer_pct"].mean()]

    x = np.arange(len(metrikler))
    width = 0.35

    bars1 = axes[0, 0].bar(x - width/2, baseline_vals, width, label="Baseline", color=COLOR_BASELINE)
    bars2 = axes[0, 0].bar(x + width/2, finetuned_vals, width, label="Fine-tuned", color=COLOR_FINETUNED)
    axes[0, 0].set_ylabel("Hata Oranı (%)", fontsize=11)
    axes[0, 0].set_title("Ortalama WER ve CER Karşılaştırması", fontsize=12, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metrikler, fontsize=11)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(alpha=0.3, axis="y")

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, height + 0.5,
                            f"{height:.1f}", ha="center", fontsize=10, fontweight="bold")

    # --- Panel 2: WER dağılımı (0-150 ile sınırlı) ---
    # Outlier'ları kes (WER > 150 olanları 150'de topla)
    baseline_clipped = df["baseline_wer_pct"].clip(upper=150)
    finetuned_clipped = df["finetuned_wer_pct"].clip(upper=150)

    bins = np.linspace(0, 150, 31)
    axes[0, 1].hist(baseline_clipped, bins=bins, alpha=0.6, label="Baseline", color=COLOR_BASELINE)
    axes[0, 1].hist(finetuned_clipped, bins=bins, alpha=0.6, label="Fine-tuned", color=COLOR_FINETUNED)
    axes[0, 1].set_xlabel("WER (%) [150+ değerler 150'de toplandı]", fontsize=10)
    axes[0, 1].set_ylabel("Örnek Sayısı", fontsize=11)
    axes[0, 1].set_title("WER Dağılımı (Sınırlandırılmış)", fontsize=12, fontweight="bold")
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(alpha=0.3)

    # --- Panel 3: İyileşen/Kötüleşen/Aynı pasta grafiği ---
    iyilesen = (df["wer_iyilesme"] > 0).sum()
    kotulesin = (df["wer_iyilesme"] < 0).sum()
    ayni = (df["wer_iyilesme"] == 0).sum()

    sizes = [iyilesen, ayni, kotulesin]
    labels = [f"İyileşen\n({iyilesen})", f"Aynı\n({ayni})", f"Kötüleşen\n({kotulesin})"]
    colors = [COLOR_FINETUNED, COLOR_NEUTRAL, COLOR_BASELINE]

    axes[1, 0].pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
                   startangle=90, textprops={"fontsize": 10})
    axes[1, 0].set_title("Fine-tuning Etkisi (Örnek Bazında)", fontsize=12, fontweight="bold")

    # --- Panel 4: Box plot (medyan ve dağılım) ---
    # Outlier'sız box plot için WER'i 150 ile sınırla
    box_data = [baseline_clipped, finetuned_clipped]
    bp = axes[1, 1].boxplot(box_data, labels=["Baseline", "Fine-tuned"],
                            patch_artist=True, showmeans=True)
    bp["boxes"][0].set_facecolor(COLOR_BASELINE)
    bp["boxes"][1].set_facecolor(COLOR_FINETUNED)
    for box in bp["boxes"]:
        box.set_alpha(0.6)
    axes[1, 1].set_ylabel("WER (%)", fontsize=11)
    axes[1, 1].set_title("WER Dağılımı Box Plot", fontsize=12, fontweight="bold")
    axes[1, 1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "wer_comparison_clean.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ wer_comparison_clean.png kaydedildi (4 panel)")


def detayli_histogram(df):
    """Sadece dağılım, daha detaylı."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol: 0-100 aralığı detaylı
    baseline_100 = df[df["baseline_wer_pct"] <= 100]["baseline_wer_pct"]
    finetuned_100 = df[df["finetuned_wer_pct"] <= 100]["finetuned_wer_pct"]

    bins = np.linspace(0, 100, 21)
    axes[0].hist(baseline_100, bins=bins, alpha=0.6, label="Baseline", color=COLOR_BASELINE)
    axes[0].hist(finetuned_100, bins=bins, alpha=0.6, label="Fine-tuned", color=COLOR_FINETUNED)
    axes[0].set_xlabel("WER (%)", fontsize=11)
    axes[0].set_ylabel("Örnek Sayısı", fontsize=11)
    axes[0].set_title("WER Dağılımı (0-100% aralığı)", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)

    # Sağ: Kümülatif dağılım (CDF)
    baseline_sorted = np.sort(df["baseline_wer_pct"].clip(upper=150))
    finetuned_sorted = np.sort(df["finetuned_wer_pct"].clip(upper=150))
    baseline_cdf = np.arange(1, len(baseline_sorted) + 1) / len(baseline_sorted)
    finetuned_cdf = np.arange(1, len(finetuned_sorted) + 1) / len(finetuned_sorted)

    axes[1].plot(baseline_sorted, baseline_cdf * 100, label="Baseline", color=COLOR_BASELINE, linewidth=2)
    axes[1].plot(finetuned_sorted, finetuned_cdf * 100, label="Fine-tuned", color=COLOR_FINETUNED, linewidth=2)
    axes[1].set_xlabel("WER (%)", fontsize=11)
    axes[1].set_ylabel("Kümülatif Örnek Yüzdesi (%)", fontsize=11)
    axes[1].set_title("Kümülatif WER Dağılımı (CDF)", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0, 150)

    # CDF'e açıklama: "fine-tuned eğrisi sola yatık = daha iyi"
    axes[1].axhline(y=50, color="gray", linestyle="--", alpha=0.5)
    axes[1].text(120, 52, "Medyan", fontsize=9, color="gray")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "wer_distribution_clean.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ wer_distribution_clean.png kaydedildi (histogram + CDF)")


def istatistik_ozet(df):
    """Konsola detaylı istatistik yazdır."""
    print("\n" + "=" * 60)
    print("📊 DETAYLI İSTATİSTİKLER")
    print("=" * 60)

    print(f"\nToplam test örneği: {len(df)}")

    print(f"\n{'Metrik':<25} {'Baseline':<12} {'Fine-tuned':<12}")
    print("-" * 50)
    print(f"{'Ortalama WER (%)':<25} {df['baseline_wer_pct'].mean():<12.2f} {df['finetuned_wer_pct'].mean():<12.2f}")
    print(f"{'Medyan WER (%)':<25} {df['baseline_wer_pct'].median():<12.2f} {df['finetuned_wer_pct'].median():<12.2f}")
    print(f"{'Ortalama CER (%)':<25} {df['baseline_cer_pct'].mean():<12.2f} {df['finetuned_cer_pct'].mean():<12.2f}")
    print(f"{'Medyan CER (%)':<25} {df['baseline_cer_pct'].median():<12.2f} {df['finetuned_cer_pct'].median():<12.2f}")

    # Medyan, ortalamadan daha güvenilir çünkü outlier'lardan etkilenmez
    print(f"\n💡 Not: Medyan WER, outlier'lardan etkilenmediği için")
    print(f"   ortalamadan daha güvenilir bir ölçüdür.")

    # Mükemmel transkripsiyon sayısı (WER = 0)
    baseline_perfect = (df["baseline_wer_pct"] == 0).sum()
    finetuned_perfect = (df["finetuned_wer_pct"] == 0).sum()
    print(f"\nMükemmel transkripsiyon (WER=0):")
    print(f"   Baseline:   {baseline_perfect} ({baseline_perfect/len(df)*100:.1f}%)")
    print(f"   Fine-tuned: {finetuned_perfect} ({finetuned_perfect/len(df)*100:.1f}%)")


def main():
    print("=" * 60)
    print("📊 GRAFİK DÜZELTME")
    print("=" * 60)

    df = veri_yukle()
    if df is None:
        return

    print(f"✓ {len(df)} örnek yüklendi")

    ana_karsilastirma_grafigi(df)
    detayli_histogram(df)
    istatistik_ozet(df)

    print(f"\n✅ Tüm grafikler '{RESULTS_DIR}' klasörüne kaydedildi!")
    print("\nRapor için kullanabileceğin grafikler:")
    print("  1. wer_comparison_clean.png  → Ana 4-panel karşılaştırma")
    print("  2. wer_distribution_clean.png → Histogram + CDF")


if __name__ == "__main__":
    main()
