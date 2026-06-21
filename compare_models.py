"""
Baseline vs Fine-tuned Whisper Karşılaştırma Scripti
=====================================================

Bu script MacBook'ta çalışır ve iki modeli aynı test setinde karşılaştırır:
1. Baseline whisper-small (fine-tune edilmemiş, orijinal)
2. Fine-tuned model
Çıktılar:
- results/comparison_results.csv   → Her test örneği için iki modelin çıktısı + WER
- results/comparison_summary.json   → Genel istatistikler
- results/wer_comparison.png        → Karşılaştırma grafiği
- results/improvement_examples.txt  → En çok iyileşen örnekler

"""

import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import librosa
from tqdm import tqdm
from jiwer import wer, cer
import matplotlib.pyplot as plt
from transformers import pipeline


# Hazırlanmış veri (test seti burada)
PREPARED_DATA_PATH = Path("./prepared_data")

# Fine-tuned model klasörü (Drive'dan indirdiğin)
FINETUNED_MODEL_PATH = Path("./final_model")

# Sonuçların kaydedileceği yer
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(exist_ok=True)

# Baseline model adı (internetten indirilir, ~480 MB)
BASELINE_MODEL = "openai/whisper-small"

# Kaç test örneği kullanılsın? (None = hepsi)
MAX_TEST_SAMPLES = None

# ============================================================
# CİHAZ
# ============================================================
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
print(f"🖥️  Cihaz: {DEVICE}")


def normalize_text(text: str) -> str:
    """WER karşılaştırması için metni standartlaştır."""
    return text.lower().strip()


def model_yukle(model_path, model_adi: str):
    """Whisper modelini pipeline olarak yükle."""
    print(f"\n📥 {model_adi} yükleniyor: {model_path}")
    pipe = pipeline(
        "automatic-speech-recognition",
        model=str(model_path),
        device=DEVICE if DEVICE != "mps" else -1,  # MPS pipeline'da sorunlu, CPU kullan
    )
    print(f"✓ {model_adi} hazır")
    return pipe


def transkribe_et(pipe, audio_path: str) -> tuple[str, float]:
    """Ses dosyasını transkribe et, süreyi ölç."""
    audio, sr = librosa.load(audio_path, sr=16000)
    start = time.time()
    result = pipe(
        audio,
        generate_kwargs={"language": "turkish", "task": "transcribe"},
    )
    elapsed = time.time() - start
    return result["text"].strip(), elapsed


def main():
    print("=" * 60)
    print("🔬 BASELINE vs FINE-TUNED WHISPER KARŞILAŞTIRMA")
    print("=" * 60)

    # 1. Test setini yükle
    test_csv = PREPARED_DATA_PATH / "test.csv"
    if not test_csv.exists():
        print(f"❌ Test CSV bulunamadı: {test_csv}")
        return

    test_df = pd.read_csv(test_csv)
    test_df["audio_full"] = test_df["audio_path"].apply(
        lambda x: str(PREPARED_DATA_PATH / "test" / x)
    )

    if MAX_TEST_SAMPLES:
        test_df = test_df.head(MAX_TEST_SAMPLES)

    print(f"\n📊 Test seti: {len(test_df)} örnek")

    # 2. Modelleri yükle
    baseline_pipe = model_yukle(BASELINE_MODEL, "Baseline whisper-small")
    finetuned_pipe = model_yukle(FINETUNED_MODEL_PATH, "Fine-tuned model")

    # 3. Her örnek için iki modeli de çalıştır
    print(f"\n🎙️  Transkripsiyon başlıyor ({len(test_df)} örnek × 2 model)...")
    sonuclar = []

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Test"):
        audio_path = row["audio_full"]
        referans = row["sentence"]

        # Baseline
        try:
            baseline_text, baseline_time = transkribe_et(baseline_pipe, audio_path)
        except Exception as e:
            print(f"\n⚠ Baseline hata ({audio_path}): {e}")
            continue

        # Fine-tuned
        try:
            finetuned_text, finetuned_time = transkribe_et(finetuned_pipe, audio_path)
        except Exception as e:
            print(f"\n⚠ Fine-tuned hata ({audio_path}): {e}")
            continue

        # WER ve CER hesapla
        ref_norm = normalize_text(referans)
        baseline_wer = wer(ref_norm, normalize_text(baseline_text))
        finetuned_wer = wer(ref_norm, normalize_text(finetuned_text))
        baseline_cer = cer(ref_norm, normalize_text(baseline_text))
        finetuned_cer = cer(ref_norm, normalize_text(finetuned_text))

        sonuclar.append({
            "referans": referans,
            "baseline_cikti": baseline_text,
            "finetuned_cikti": finetuned_text,
            "baseline_wer": baseline_wer,
            "finetuned_wer": finetuned_wer,
            "baseline_cer": baseline_cer,
            "finetuned_cer": finetuned_cer,
            "wer_iyilesme": baseline_wer - finetuned_wer,  # pozitif = iyileşme
            "baseline_sure": baseline_time,
            "finetuned_sure": finetuned_time,
        })

    # 4. DataFrame'e çevir, kaydet
    results_df = pd.DataFrame(sonuclar)
    results_df.to_csv(RESULTS_DIR / "comparison_results.csv", index=False, encoding="utf-8")
    print(f"\n💾 Detaylı sonuçlar kaydedildi: comparison_results.csv")

    # 5. Genel istatistikler
    ozet = {
        "test_ornegi_sayisi": len(results_df),
        "baseline": {
            "ortalama_wer": float(results_df["baseline_wer"].mean() * 100),
            "ortalama_cer": float(results_df["baseline_cer"].mean() * 100),
            "ortalama_sure_sn": float(results_df["baseline_sure"].mean()),
        },
        "finetuned": {
            "ortalama_wer": float(results_df["finetuned_wer"].mean() * 100),
            "ortalama_cer": float(results_df["finetuned_cer"].mean() * 100),
            "ortalama_sure_sn": float(results_df["finetuned_sure"].mean()),
        },
        "iyilesme": {
            "wer_puan": float((results_df["baseline_wer"].mean() - results_df["finetuned_wer"].mean()) * 100),
            "cer_puan": float((results_df["baseline_cer"].mean() - results_df["finetuned_cer"].mean()) * 100),
            "iyilesen_ornek_sayisi": int((results_df["wer_iyilesme"] > 0).sum()),
            "kotulesin_ornek_sayisi": int((results_df["wer_iyilesme"] < 0).sum()),
            "ayni_kalan": int((results_df["wer_iyilesme"] == 0).sum()),
        }
    }

    with open(RESULTS_DIR / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)

    # 6. Konsola özet yazdır
    print("\n" + "=" * 60)
    print("📊 KARŞILAŞTIRMA SONUÇLARI")
    print("=" * 60)
    print(f"\nTest örneği: {ozet['test_ornegi_sayisi']}")
    print(f"\n{'Metrik':<20} {'Baseline':<15} {'Fine-tuned':<15} {'İyileşme':<10}")
    print("-" * 60)
    print(f"{'Ortalama WER':<20} {ozet['baseline']['ortalama_wer']:<15.2f} {ozet['finetuned']['ortalama_wer']:<15.2f} {ozet['iyilesme']['wer_puan']:<10.2f}")
    print(f"{'Ortalama CER':<20} {ozet['baseline']['ortalama_cer']:<15.2f} {ozet['finetuned']['ortalama_cer']:<15.2f} {ozet['iyilesme']['cer_puan']:<10.2f}")
    print(f"{'Ortalama Süre(s)':<20} {ozet['baseline']['ortalama_sure_sn']:<15.2f} {ozet['finetuned']['ortalama_sure_sn']:<15.2f}")
    print(f"\nİyileşen örnek: {ozet['iyilesme']['iyilesen_ornek_sayisi']}")
    print(f"Kötüleşen örnek: {ozet['iyilesme']['kotulesin_ornek_sayisi']}")
    print(f"Aynı kalan: {ozet['iyilesme']['ayni_kalan']}")

    # 7. Grafik
    grafik_ciz(ozet, results_df)

    # 8. En çok iyileşen örnekler (rapor için)
    iyilesme_ornekleri_kaydet(results_df)

    print(f"\n✅ Tüm sonuçlar '{RESULTS_DIR}' klasöründe!")


def grafik_ciz(ozet, results_df):
    """Karşılaştırma grafikleri çiz."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol: WER/CER bar grafiği
    metrikler = ["WER", "CER"]
    baseline_vals = [ozet["baseline"]["ortalama_wer"], ozet["baseline"]["ortalama_cer"]]
    finetuned_vals = [ozet["finetuned"]["ortalama_wer"], ozet["finetuned"]["ortalama_cer"]]

    x = np.arange(len(metrikler))
    width = 0.35

    axes[0].bar(x - width/2, baseline_vals, width, label="Baseline", color="#e74c3c")
    axes[0].bar(x + width/2, finetuned_vals, width, label="Fine-tuned", color="#2ecc71")
    axes[0].set_ylabel("Hata Oranı (%)")
    axes[0].set_title("Ortalama WER ve CER Karşılaştırması")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrikler)
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    # Değerleri çubukların üstüne yaz
    for i, (b, f) in enumerate(zip(baseline_vals, finetuned_vals)):
        axes[0].text(i - width/2, b + 0.5, f"{b:.1f}", ha="center", fontsize=9)
        axes[0].text(i + width/2, f + 0.5, f"{f:.1f}", ha="center", fontsize=9)

    # Sağ: WER dağılımı histogram
    axes[1].hist(results_df["baseline_wer"] * 100, bins=30, alpha=0.5, label="Baseline", color="#e74c3c")
    axes[1].hist(results_df["finetuned_wer"] * 100, bins=30, alpha=0.5, label="Fine-tuned", color="#2ecc71")
    axes[1].set_xlabel("WER (%)")
    axes[1].set_ylabel("Örnek Sayısı")
    axes[1].set_title("WER Dağılımı")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "wer_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"📊 Grafik kaydedildi: wer_comparison.png")


def iyilesme_ornekleri_kaydet(results_df):
    """En çok iyileşen ve kötüleşen örnekleri rapor için kaydet."""
    # İyileşmeye göre sırala
    sorted_df = results_df.sort_values("wer_iyilesme", ascending=False)

    with open(RESULTS_DIR / "improvement_examples.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("EN ÇOK İYİLEŞEN 10 ÖRNEK (Fine-tuning'in faydası)\n")
        f.write("=" * 70 + "\n\n")
        for _, row in sorted_df.head(10).iterrows():
            f.write(f"📝 Referans:   {row['referans']}\n")
            f.write(f"❌ Baseline:   {row['baseline_cikti']} (WER: {row['baseline_wer']*100:.1f}%)\n")
            f.write(f"✅ Fine-tuned: {row['finetuned_cikti']} (WER: {row['finetuned_wer']*100:.1f}%)\n")
            f.write(f"   İyileşme: {row['wer_iyilesme']*100:.1f} puan\n\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("EN ÇOK KÖTÜLEŞEN 5 ÖRNEK (varsa)\n")
        f.write("=" * 70 + "\n\n")
        for _, row in sorted_df.tail(5).iterrows():
            if row["wer_iyilesme"] < 0:
                f.write(f"📝 Referans:   {row['referans']}\n")
                f.write(f"✅ Baseline:   {row['baseline_cikti']} (WER: {row['baseline_wer']*100:.1f}%)\n")
                f.write(f"❌ Fine-tuned: {row['finetuned_cikti']} (WER: {row['finetuned_wer']*100:.1f}%)\n")
                f.write(f"   Kötüleşme: {row['wer_iyilesme']*100:.1f} puan\n\n")

    print(f"📄 İyileşme örnekleri kaydedildi: improvement_examples.txt")


if __name__ == "__main__":
    main()
