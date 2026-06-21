"""
Türkçe Whisper Karşılaştırma Demo (Gradio)
===========================================
Baseline Whisper-small ve Fine-tuned modeli yan yana karşılaştıran
interaktif web arayüzü.
Gradio 4.x, 5.x ve 6.x ile uyumludur.
"""

import time
from pathlib import Path

import gradio as gr
import torch
import librosa
from transformers import pipeline
from jiwer import wer

# ============================================================
# AYARLAR
# ============================================================
FINETUNED_MODEL_PATH = Path("./final_model")
BASELINE_MODEL = "openai/whisper-small"

if torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = -1  # CPU

print("=" * 60)
print("🎙️  Türkçe Whisper Karşılaştırma Demo")
print("=" * 60)

# ============================================================
# MODELLERİ YÜKLE
# ============================================================
print("\n📥 Baseline model yükleniyor (whisper-small)...")
baseline_pipe = pipeline(
    "automatic-speech-recognition",
    model=BASELINE_MODEL,
    device=DEVICE,
)
print("✓ Baseline hazır")

print(f"\n📥 Fine-tuned model yükleniyor: {FINETUNED_MODEL_PATH}")
finetuned_pipe = pipeline(
    "automatic-speech-recognition",
    model=str(FINETUNED_MODEL_PATH),
    device=DEVICE,
)
print("✓ Fine-tuned hazır")
print("\n🚀 Arayüz başlatılıyor...\n")


# ============================================================
# TRANSKRİPSİYON FONKSİYONU
# ============================================================
def karsilastir(audio_path, referans_metin):
    """Her iki modelle transkripsiyon yap ve karşılaştır."""
    if audio_path is None:
        return "", "", "❌ Lütfen önce ses kaydedin veya dosya yükleyin."

    try:
        audio, sr = librosa.load(audio_path, sr=16000)

        # Baseline
        t0 = time.time()
        baseline_result = baseline_pipe(
        audio,
        return_timestamps=True,
        generate_kwargs={"language": "turkish", "task": "transcribe"},
        )
        baseline_text = baseline_result["text"].strip()
        baseline_time = time.time() - t0

        # Fine-tuned
        t0 = time.time()
        finetuned_result = finetuned_pipe(
        audio,
        return_timestamps=True,
        generate_kwargs={"language": "turkish", "task": "transcribe"},
        )
        finetuned_text = finetuned_result["text"].strip()
        finetuned_time = time.time() - t0

        durum = (
            f"✓ Tamamlandı | "
            f"Baseline: {baseline_time:.1f}s | "
            f"Fine-tuned: {finetuned_time:.1f}s"
        )

        if referans_metin and referans_metin.strip():
            ref = referans_metin.lower().strip()
            baseline_wer = wer(ref, baseline_text.lower().strip()) * 100
            finetuned_wer = wer(ref, finetuned_text.lower().strip()) * 100
            iyilesme = baseline_wer - finetuned_wer
            durum += (
                f"\n📊 WER → Baseline: {baseline_wer:.1f}% | "
                f"Fine-tuned: {finetuned_wer:.1f}% | "
                f"İyileşme: {iyilesme:+.1f} puan"
            )

        return baseline_text, finetuned_text, durum

    except Exception as e:
        return "", "", f"❌ Hata: {str(e)}"


# ============================================================
# GRADIO ARAYÜZÜ (Gradio 4/5/6 uyumlu)
# ============================================================
with gr.Blocks(title="Türkçe Whisper Karşılaştırma") as demo:
    gr.Markdown(
        """
        # 🎙️ Türkçe Konuşma Tanıma: Baseline vs Fine-tuned Whisper

        Bu demo, **OpenAI Whisper-small** modelinin Türkçe performansını,
        **Mozilla Common Voice** ile fine-tune edilmiş versiyonuyla karşılaştırır.

        ### Nasıl kullanılır:
        1. Mikrofona basıp Türkçe konuşun **veya** ses dosyası yükleyin
        2. (Opsiyonel) Söylediğiniz metni "Referans" kutusuna yazın → WER hesaplanır
        3. "Karşılaştır" butonuna basın
        4. İki modelin çıktısını yan yana görün

        💡 *Tüm işlem cihazınızda yerel olarak yapılır — hiçbir veri sunucuya gönderilmez (KVKK uyumlu).*
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="🎤 Ses Kaydı veya Dosya",
            )
            referans_input = gr.Textbox(
                label="📝 Referans Metin (opsiyonel - WER hesabı için)",
                placeholder="Söylediğiniz cümleyi buraya yazarsanız WER hesaplanır...",
                lines=2,
            )
            karsilastir_btn = gr.Button("▶️ Karşılaştır", variant="primary", size="lg")
            durum_box = gr.Textbox(label="Durum", interactive=False, lines=3)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### ❌ Baseline Whisper-small")
            baseline_output = gr.Textbox(
                label="Fine-tune edilmemiş (orijinal)",
                lines=4,
            )
        with gr.Column():
            gr.Markdown("### ✅ Fine-tuned Model")
            finetuned_output = gr.Textbox(
                label="Türkçe Common Voice ile eğitilmiş",
                lines=4,
            )

    gr.Markdown(
        """
        ---
        ### 📊 Proje Sonuçları (315 test örneği)
        | Metrik | Baseline | Fine-tuned | İyileşme |
        |--------|----------|------------|----------|
        | Ortalama WER | %36.3 | %18.6 | **%17.7 puan** ↓ |
        | Ortalama CER | %24.8 | %4.0 | **%20.8 puan** ↓ |
        """
    )

    karsilastir_btn.click(
        fn=karsilastir,
        inputs=[audio_input, referans_input],
        outputs=[baseline_output, finetuned_output, durum_box],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
