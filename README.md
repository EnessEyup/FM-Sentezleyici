# FM Sentezleyici 🎛️

Sayısal Ses dersi dönem projesi. Python ile gerçek zamanlı FM (Frekans Modülasyonu) ses sentezleyici.

## Özellikler

- Gerçek zamanlı FM sentezleme (faz sürekliliği ile streaming)
- ADSR zarfı (Attack, Decay, Sustain, Release)
- 4 farklı modülatör dalga formu (Sinüs, Kare, Testere, Üçgen)
- 5 hazır preset (Çan, Bas, Metalik, Lazer, Organ)
- Canlı osiloskop ve FFT spektrum görselleştirme (20 FPS)
- Parametre animasyonu (ses morfolojisi gösterimi)
- WAV dışa aktarma ve spektrogram analizi
- Modern dark theme GUI

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py
```

## Dosya Yapısı

- `fm_synth.py` — FM sentez matematiği, ADSR zarfı, `FMSynthesizer` streaming sınıfı
- `audio_player.py` — `sounddevice` üzerine kurulu `StreamPlayer` (callback tabanlı çalma)
- `main.py` — CustomTkinter GUI, gömülü matplotlib görselleştirme, animasyon motoru

## Kullanım İpuçları

- **Preset** menüsünden hazır seslerden birini seçerek başlayabilirsin.
- **Modülatör dalga formunu** değiştirerek karakteristik değişimini gözlemle (kare/testere harmonik açısından zengindir).
- **Sesi Çal** sonrası slider'ları oynatınca sağdaki grafikler 🔴 canlı modda parametre değişimini anında yansıtır.
- **Animasyon** ile bir parametreyi (örn. Mod. İndeksi 0 → 20, 5 sn) zamanla değiştirerek FM'in sidebandlarının nasıl doğduğunu görselleştirebilirsin.
