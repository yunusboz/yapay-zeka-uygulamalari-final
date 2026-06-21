"""
Common Voice Türkçe Verisini Hazırlama Scripti
================================================

Bu script:
1. Common Voice validated.tsv dosyasını okur
2. Kaliteli kayıtları filtreler (up_votes >= 2, down_votes = 0)
3. Belirli bir süre limitinde (örn: 5 saat) en kaliteli kayıtları seçer
4. Train/Val/Test böler
5. Ses dosyalarını 16 kHz'e dönüştürür ve hedef klasöre kopyalar
6. CSV manifest dosyaları oluşturur (Whisper fine-tuning formatı)


Çıktı:
    OUTPUT_PATH/
    ├── train/clips/    # Eğitim ses dosyaları (WAV, 16kHz)
    ├── val/clips/      # Doğrulama ses dosyaları
    ├── test/clips/     # Test ses dosyaları
    ├── train.csv       # Manifest: dosya yolu + cümle
    ├── val.csv
    ├── test.csv
    └── stats.json      # İstatistikler
"""

import os
import json
import shutil
from pathlib import Path

import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm

# ============================================================
# KONFİGÜRASYON - BU DEĞİŞKENLERİ KENDİNE GÖRE AYARLA
# ============================================================

# Common Voice klasörünün yolu (validated.tsv ve clips/ burada)
CV_PATH = Path("/Users/yunusbozkurt/Desktop/yuksek_lisans/yapay_zeka_uygulamalari/final/whisper_finetuning/cv-corpus-25.0-2026-03-09/tr")


# Hazırlanan verinin gideceği yer (Drive'a yüklemek için)
OUTPUT_PATH = Path("./prepared_data")

# Toplam hedef ses süresi (saat). 5 saat = ~2000-3000 cümle.
TARGET_HOURS = 5.0

# Bölme oranları
TRAIN_RATIO = 0.85
VAL_RATIO = 0.075
TEST_RATIO = 0.075

# Hedef sample rate
TARGET_SR = 16000

# Filtreleme kriterleri
MIN_UP_VOTES = 2          # En az 2 onay almış kayıtlar
MAX_DOWN_VOTES = 0         # Hiç red almamış
MIN_DURATION_SEC = 1.0     # 1 saniyeden kısa kayıtları atla
MAX_DURATION_SEC = 20.0    # 20 saniyeden uzun kayıtları atla (Whisper limiti 30s)

# Rastgele seed
RANDOM_SEED = 42

# ============================================================


def klasorleri_olustur():
    """Çıktı klasörlerini oluştur."""
    for split in ["train", "val", "test"]:
        (OUTPUT_PATH / split / "clips").mkdir(parents=True, exist_ok=True)


def validated_oku():
    """validated.tsv dosyasını oku."""
    validated_path = CV_PATH / "validated.tsv"
    if not validated_path.exists():
        raise FileNotFoundError(f"validated.tsv bulunamadı: {validated_path}")

    print(f"📥 validated.tsv okunuyor...")
    df = pd.read_csv(validated_path, sep="\t", low_memory=False)
    print(f"✓ Toplam kayıt: {len(df):,}")
    return df


def kaliteli_kayitlari_filtrele(df: pd.DataFrame) -> pd.DataFrame:
    """Kalite filtreleri uygula."""
    print("\n🔍 Kalite filtreleri uygulanıyor...")
    onceki_sayi = len(df)

    # up_votes ve down_votes kriterleri
    df = df[df["up_votes"] >= MIN_UP_VOTES]
    df = df[df["down_votes"] <= MAX_DOWN_VOTES]

    # NaN olan transkripsiyonları çıkar
    df = df.dropna(subset=["sentence"])
    df = df[df["sentence"].str.strip().str.len() > 0]

    # Çok kısa cümleleri çıkar (en az 3 kelime)
    df = df[df["sentence"].str.split().str.len() >= 3]

    print(f"   {onceki_sayi:,} → {len(df):,} kayıt kaldı")
    return df.reset_index(drop=True)


def sure_hesapla(df: pd.DataFrame) -> pd.DataFrame:
    """Her ses dosyasının süresini hesapla (saniye)."""
    print("\n⏱  Ses süreleri hesaplanıyor (biraz zaman alabilir)...")

    # Eğer clip_durations.tsv varsa onu kullan (çok daha hızlı)
    clip_durations_path = CV_PATH / "clip_durations.tsv"
    if clip_durations_path.exists():
        print("   ✓ clip_durations.tsv bulundu, kullanılıyor")
        durations_df = pd.read_csv(clip_durations_path, sep="\t")
        # "duration[ms]" sütunu ms cinsindense, saniyeye çevir
        if "duration[ms]" in durations_df.columns:
            durations_df["duration_sec"] = durations_df["duration[ms]"] / 1000.0
        df = df.merge(durations_df[["clip", "duration_sec"]],
                      left_on="path", right_on="clip", how="left")
        df = df.drop(columns=["clip"])
    else:
        # Manuel hesapla (yavaş)
        print("   ⚠ clip_durations.tsv yok, manuel hesaplanıyor (~5-10 dk)")
        sureler = []
        for path in tqdm(df["path"], desc="Süreler"):
            tam_yol = CV_PATH / "clips" / path
            try:
                duration = librosa.get_duration(path=str(tam_yol))
                sureler.append(duration)
            except Exception:
                sureler.append(0)
        df["duration_sec"] = sureler

    # Süresi 0 olanları çıkar (okunamayan dosyalar)
    df = df[df["duration_sec"] > 0]

    # Süre filtreleri
    df = df[(df["duration_sec"] >= MIN_DURATION_SEC) &
            (df["duration_sec"] <= MAX_DURATION_SEC)]

    toplam_sure = df["duration_sec"].sum() / 3600
    print(f"   Toplam süre: {toplam_sure:.1f} saat ({len(df):,} kayıt)")
    return df.reset_index(drop=True)


def hedef_sureye_kucult(df: pd.DataFrame) -> pd.DataFrame:
    """Hedef süreye ulaşacak şekilde rastgele örnekle."""
    print(f"\n🎯 Hedef süre: {TARGET_HOURS} saat")

    # Rastgele karıştır
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Kümülatif süre hesapla
    df["cum_duration_h"] = df["duration_sec"].cumsum() / 3600

    # Hedef süreyi geçene kadar al
    df = df[df["cum_duration_h"] <= TARGET_HOURS].drop(columns=["cum_duration_h"])

    toplam_sure = df["duration_sec"].sum() / 3600
    print(f"   ✓ Seçilen: {toplam_sure:.2f} saat ({len(df):,} kayıt)")
    return df.reset_index(drop=True)


def split_yap(df: pd.DataFrame) -> tuple:
    """Train/Val/Test böl."""
    print(f"\n📊 Veri bölünüyor: {TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%}")

    n = len(df)
    train_size = int(n * TRAIN_RATIO)
    val_size = int(n * VAL_RATIO)

    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size:train_size + val_size].copy()
    test_df = df.iloc[train_size + val_size:].copy()

    print(f"   Train: {len(train_df):,} kayıt ({train_df['duration_sec'].sum()/3600:.2f} saat)")
    print(f"   Val:   {len(val_df):,} kayıt ({val_df['duration_sec'].sum()/3600:.2f} saat)")
    print(f"   Test:  {len(test_df):,} kayıt ({test_df['duration_sec'].sum()/3600:.2f} saat)")

    return train_df, val_df, test_df


def ses_donustur_ve_kopyala(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Ses dosyalarını 16 kHz'e dönüştür ve hedef klasöre kopyala."""
    print(f"\n🔄 {split_name} ses dosyaları işleniyor...")

    yeni_yollar = []
    for path in tqdm(df["path"], desc=f"{split_name}"):
        kaynak = CV_PATH / "clips" / path
        # Yeni dosya adı: original adı .wav uzantısı ile
        yeni_ad = Path(path).stem + ".wav"
        hedef = OUTPUT_PATH / split_name / "clips" / yeni_ad

        if not hedef.exists():
            try:
                # Yükle (her formatı destekler), 16 kHz'e dönüştür, kaydet
                audio, _ = librosa.load(str(kaynak), sr=TARGET_SR, mono=True)
                sf.write(str(hedef), audio, TARGET_SR, subtype="PCM_16")
            except Exception as e:
                print(f"\n⚠ Hata: {path} - {e}")
                yeni_yollar.append(None)
                continue

        yeni_yollar.append(f"clips/{yeni_ad}")

    df["audio_path"] = yeni_yollar
    df = df.dropna(subset=["audio_path"]).reset_index(drop=True)
    return df


def manifest_olustur(df: pd.DataFrame, split_name: str):
    """Whisper fine-tuning için CSV manifest oluştur."""
    manifest = df[["audio_path", "sentence", "duration_sec"]].copy()
    manifest.columns = ["audio_path", "sentence", "duration"]

    output_file = OUTPUT_PATH / f"{split_name}.csv"
    manifest.to_csv(output_file, index=False, encoding="utf-8")
    print(f"   ✓ Manifest kaydedildi: {output_file.name} ({len(manifest)} satır)")


def main():
    print("=" * 60)
    print("📦 COMMON VOICE TÜRKÇE VERİ HAZIRLAMA")
    print("=" * 60)
    print(f"Kaynak: {CV_PATH}")
    print(f"Hedef: {OUTPUT_PATH}")
    print(f"Hedef süre: {TARGET_HOURS} saat")

    # Yol kontrolü
    if not CV_PATH.exists():
        print(f"\n❌ Common Voice klasörü bulunamadı: {CV_PATH}")
        print("   Lütfen CV_PATH değişkenini kontrol et!")
        return

    klasorleri_olustur()

    # 1. validated.tsv oku
    df = validated_oku()

    # 2. Kalite filtreleri
    df = kaliteli_kayitlari_filtrele(df)

    # 3. Süreleri hesapla
    df = sure_hesapla(df)

    # 4. Hedef süreye küçült
    df = hedef_sureye_kucult(df)

    # 5. Train/Val/Test böl
    train_df, val_df, test_df = split_yap(df)

    # 6. Ses dosyalarını dönüştür ve kopyala
    train_df = ses_donustur_ve_kopyala(train_df, "train")
    val_df = ses_donustur_ve_kopyala(val_df, "val")
    test_df = ses_donustur_ve_kopyala(test_df, "test")

    # 7. Manifest dosyaları
    print("\n📝 Manifest dosyaları oluşturuluyor...")
    manifest_olustur(train_df, "train")
    manifest_olustur(val_df, "val")
    manifest_olustur(test_df, "test")

    # 8. İstatistikler
    stats = {
        "total_records": len(train_df) + len(val_df) + len(test_df),
        "total_hours": (train_df["duration_sec"].sum() + val_df["duration_sec"].sum() + test_df["duration_sec"].sum()) / 3600,
        "train": {
            "records": len(train_df),
            "hours": train_df["duration_sec"].sum() / 3600,
            "avg_duration_sec": float(train_df["duration_sec"].mean()),
        },
        "val": {
            "records": len(val_df),
            "hours": val_df["duration_sec"].sum() / 3600,
        },
        "test": {
            "records": len(test_df),
            "hours": test_df["duration_sec"].sum() / 3600,
        },
        "sentence_stats": {
            "avg_words": float(train_df["sentence"].str.split().str.len().mean()),
            "max_words": int(train_df["sentence"].str.split().str.len().max()),
            "min_words": int(train_df["sentence"].str.split().str.len().min()),
        }
    }

    with open(OUTPUT_PATH / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Özet
    print("\n" + "=" * 60)
    print("✅ VERİ HAZIRLAMA TAMAMLANDI!")
    print("=" * 60)
    print(f"📁 Çıktı klasörü: {OUTPUT_PATH.resolve()}")
    print(f"📊 Toplam: {stats['total_records']:,} kayıt, {stats['total_hours']:.2f} saat")
    print(f"\n📋 Sonraki adımlar:")
    print(f"   1. {OUTPUT_PATH} klasörünü Google Drive'a yükle")
    print(f"   2. Colab notebook'u aç ve fine-tuning'e başla")
    print(f"   3. Boyut: ~{stats['total_hours'] * 50:.0f} MB (tahmini)")


if __name__ == "__main__":
    main()
