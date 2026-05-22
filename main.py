import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.io import wavfile
from scipy import signal as sp_signal
from tkinter import messagebox

from fm_synth import FMSynthesizer, generate_fm_sound
from audio_player import StreamPlayer

SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
WAV_FILENAME = "output.wav"
WAV_DURATION = 5.0
ANALYSIS_DURATION = 2.0
PLOT_DURATION = 1.0
WAVEFORM_WINDOW_MS = 50.0
FFT_MAX_FREQ = 10000
PLOT_DEBOUNCE_MS = 200
LIVE_REFRESH_MS = 50
ANIM_TICK_MS = 50

PRESETS = {
    "Manuel": None,
    "Çan Sesi": (440.0, 616.0, 10.0, 0.001, 0.8, 0.0, 1.5),
    "Bas Synth": (80.0, 80.0, 3.0, 0.01, 0.2, 0.6, 0.3),
    "Metalik": (800.0, 1128.0, 15.0, 0.001, 0.5, 0.0, 0.8),
    "Lazer": (1200.0, 3600.0, 8.0, 0.001, 0.05, 0.0, 0.3),
    "Organ": (440.0, 440.0, 2.0, 0.05, 0.1, 0.8, 0.1),
}

WAVEFORM_LABELS = {
    "Sinüs": "sine",
    "Kare": "square",
    "Testere": "sawtooth",
    "Üçgen": "triangle",
}

ANIM_PARAMS = {
    "Mod. İndeksi": ("mod_index", "mod_index_slider", "mod_index_label",
                     "Modülasyon İndeksi: {:.2f}"),
    "Taşıyıcı Frekans": ("carrier_freq", "carrier_slider", "carrier_label",
                         "Taşıyıcı Frekans: {:.1f} Hz"),
    "Modülatör Frekans": ("mod_freq", "mod_freq_slider", "mod_freq_label",
                          "Modülatör Frekans: {:.1f} Hz"),
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
plt.style.use("dark_background")

PLAY_COLOR = "#2a9d4e"
PLAY_HOVER = "#1f7038"
STOP_COLOR = "#a83232"
STOP_HOVER = "#7a2424"
ANIM_COLOR = "#d97e1a"
ANIM_HOVER = "#a85d10"
FIG_BG = "#2b2b2b"
AX_BG = "#1f1f1f"
HEADING_FONT = ("", 14, "bold")


class FMSynthApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("FM Sentezleyici")
        self.geometry("1150x820")
        self.minsize(1050, 700)

        self.synth = FMSynthesizer(
            carrier_freq=440.0,
            mod_freq=220.0,
            mod_index=5.0,
            sample_rate=SAMPLE_RATE,
        )
        self.player = StreamPlayer(self.synth, SAMPLE_RATE, BLOCK_SIZE)

        self.attack = 0.01
        self.decay = 0.1
        self.sustain_level = 0.7
        self.release = 0.2
        self.volume = 0.5
        self.synth.volume = self.volume

        self._applying_preset = False
        self._plot_pending = False
        self._live_timer_id = None
        self._anim_timer_id = None

        left = ctk.CTkScrollableFrame(self, width=460)
        left.pack(side="left", fill="y", padx=(10, 5), pady=10)

        right = ctk.CTkFrame(self)
        right.pack(side="left", fill="both", expand=True, padx=(5, 10), pady=10)

        self._build_left(left)
        self._build_right(right)

        self._refresh_labels()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._update_plots)

    def _build_left(self, parent):
        preset_row = ctk.CTkFrame(parent, fg_color="transparent")
        preset_row.pack(fill="x", pady=(5, 5))
        ctk.CTkLabel(preset_row, text="Preset:", width=90, anchor="w").pack(
            side="left", padx=(5, 5)
        )
        self.preset_menu = ctk.CTkOptionMenu(
            preset_row,
            values=list(PRESETS.keys()),
            command=self._on_preset_selected,
        )
        self.preset_menu.set("Manuel")
        self.preset_menu.pack(side="left", fill="x", expand=True)

        wave_row = ctk.CTkFrame(parent, fg_color="transparent")
        wave_row.pack(fill="x", pady=(5, 10))
        ctk.CTkLabel(
            wave_row, text="Mod. Dalga:", width=90, anchor="w"
        ).pack(side="left", padx=(5, 5))
        self.waveform_menu = ctk.CTkOptionMenu(
            wave_row,
            values=list(WAVEFORM_LABELS.keys()),
            command=self._on_waveform_change,
        )
        self.waveform_menu.set("Sinüs")
        self.waveform_menu.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(
            parent, text="FM Parametreleri", font=HEADING_FONT
        ).pack(anchor="w", padx=10, pady=(10, 5))

        fm_frame = ctk.CTkFrame(parent)
        fm_frame.pack(fill="x", pady=(0, 10))

        self.carrier_label = ctk.CTkLabel(fm_frame, text="")
        self.carrier_label.pack(pady=(10, 2))
        self.carrier_slider = ctk.CTkSlider(
            fm_frame, from_=20, to=2000, command=self._on_carrier_change
        )
        self.carrier_slider.set(self.synth.carrier_freq)
        self.carrier_slider.pack(fill="x", padx=20)

        self.mod_freq_label = ctk.CTkLabel(fm_frame, text="")
        self.mod_freq_label.pack(pady=(10, 2))
        self.mod_freq_slider = ctk.CTkSlider(
            fm_frame, from_=1, to=2000, command=self._on_mod_freq_change
        )
        self.mod_freq_slider.set(self.synth.mod_freq)
        self.mod_freq_slider.pack(fill="x", padx=20)

        self.mod_index_label = ctk.CTkLabel(fm_frame, text="")
        self.mod_index_label.pack(pady=(10, 2))
        self.mod_index_slider = ctk.CTkSlider(
            fm_frame, from_=0, to=20, command=self._on_mod_index_change
        )
        self.mod_index_slider.set(self.synth.mod_index)
        self.mod_index_slider.pack(fill="x", padx=20)

        self.volume_label = ctk.CTkLabel(fm_frame, text="")
        self.volume_label.pack(pady=(10, 2))
        self.volume_slider = ctk.CTkSlider(
            fm_frame, from_=0.0, to=1.0, command=self._on_volume_change
        )
        self.volume_slider.set(self.volume)
        self.volume_slider.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(
            parent, text="ADSR Zarfı", font=HEADING_FONT
        ).pack(anchor="w", padx=10, pady=(5, 5))

        adsr_frame = ctk.CTkFrame(parent)
        adsr_frame.pack(fill="x", pady=(0, 10))

        self.attack_label = ctk.CTkLabel(adsr_frame, text="")
        self.attack_label.pack(pady=(10, 2))
        self.attack_slider = ctk.CTkSlider(
            adsr_frame, from_=0.001, to=1.0, command=self._on_attack_change
        )
        self.attack_slider.set(self.attack)
        self.attack_slider.pack(fill="x", padx=20)

        self.decay_label = ctk.CTkLabel(adsr_frame, text="")
        self.decay_label.pack(pady=(10, 2))
        self.decay_slider = ctk.CTkSlider(
            adsr_frame, from_=0.01, to=1.0, command=self._on_decay_change
        )
        self.decay_slider.set(self.decay)
        self.decay_slider.pack(fill="x", padx=20)

        self.sustain_label = ctk.CTkLabel(adsr_frame, text="")
        self.sustain_label.pack(pady=(10, 2))
        self.sustain_slider = ctk.CTkSlider(
            adsr_frame, from_=0.0, to=1.0, command=self._on_sustain_change
        )
        self.sustain_slider.set(self.sustain_level)
        self.sustain_slider.pack(fill="x", padx=20)

        self.release_label = ctk.CTkLabel(adsr_frame, text="")
        self.release_label.pack(pady=(10, 2))
        self.release_slider = ctk.CTkSlider(
            adsr_frame, from_=0.01, to=2.0, command=self._on_release_change
        )
        self.release_slider.set(self.release)
        self.release_slider.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(
            parent, text="Kontroller", font=HEADING_FONT
        ).pack(anchor="w", padx=10, pady=(5, 5))

        controls = ctk.CTkFrame(parent)
        controls.pack(fill="x", pady=(0, 10))

        row1 = ctk.CTkFrame(controls, fg_color="transparent")
        row1.pack(pady=(10, 5))
        ctk.CTkButton(
            row1, text="Sesi Çal", command=self.play,
            fg_color=PLAY_COLOR, hover_color=PLAY_HOVER, width=120,
        ).pack(side="left", padx=5)
        ctk.CTkButton(
            row1, text="Durdur", command=self.stop,
            fg_color=STOP_COLOR, hover_color=STOP_HOVER, width=120,
        ).pack(side="left", padx=5)

        row2 = ctk.CTkFrame(controls, fg_color="transparent")
        row2.pack(pady=(0, 5))
        ctk.CTkButton(
            row2, text="WAV Kaydet", command=self._save_wav, width=120,
        ).pack(side="left", padx=5)
        ctk.CTkButton(
            row2, text="Analiz Göster", command=self._show_analysis, width=120,
        ).pack(side="left", padx=5)

        row3 = ctk.CTkFrame(controls, fg_color="transparent")
        row3.pack(pady=(0, 10))
        ctk.CTkButton(
            row3, text="Güncelle", command=self._update_plots, width=250,
        ).pack(side="left", padx=5)

        ctk.CTkLabel(
            parent, text="Animasyon", font=HEADING_FONT
        ).pack(anchor="w", padx=10, pady=(5, 5))

        anim_frame = ctk.CTkFrame(parent)
        anim_frame.pack(fill="x", pady=(0, 15))

        anim_row1 = ctk.CTkFrame(anim_frame, fg_color="transparent")
        anim_row1.pack(fill="x", padx=10, pady=(10, 5))
        ctk.CTkLabel(anim_row1, text="Parametre:", width=80, anchor="w").pack(
            side="left", padx=(0, 5)
        )
        self.anim_param_menu = ctk.CTkOptionMenu(
            anim_row1, values=list(ANIM_PARAMS.keys())
        )
        self.anim_param_menu.set("Mod. İndeksi")
        self.anim_param_menu.pack(side="left", fill="x", expand=True)

        anim_row2 = ctk.CTkFrame(anim_frame, fg_color="transparent")
        anim_row2.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(anim_row2, text="Başlangıç:").pack(side="left", padx=(0, 5))
        self.anim_start_entry = ctk.CTkEntry(anim_row2, width=70)
        self.anim_start_entry.insert(0, "0")
        self.anim_start_entry.pack(side="left", padx=(0, 15))
        ctk.CTkLabel(anim_row2, text="Bitiş:").pack(side="left", padx=(0, 5))
        self.anim_end_entry = ctk.CTkEntry(anim_row2, width=70)
        self.anim_end_entry.insert(0, "20")
        self.anim_end_entry.pack(side="left")

        anim_row3 = ctk.CTkFrame(anim_frame, fg_color="transparent")
        anim_row3.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(anim_row3, text="Süre (s):").pack(side="left", padx=(0, 5))
        self.anim_duration_entry = ctk.CTkEntry(anim_row3, width=70)
        self.anim_duration_entry.insert(0, "5")
        self.anim_duration_entry.pack(side="left")

        anim_row4 = ctk.CTkFrame(anim_frame, fg_color="transparent")
        anim_row4.pack(pady=(10, 10))
        ctk.CTkButton(
            anim_row4, text="Animasyonu Başlat", command=self._start_animation,
            fg_color=ANIM_COLOR, hover_color=ANIM_HOVER, width=160,
        ).pack(side="left", padx=5)
        ctk.CTkButton(
            anim_row4, text="Animasyonu Durdur", command=self._stop_animation,
            width=140,
        ).pack(side="left", padx=5)

    def _build_right(self, parent):
        ctk.CTkLabel(
            parent, text="Görselleştirme", font=HEADING_FONT
        ).pack(anchor="w", padx=15, pady=(10, 5))

        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor=FIG_BG)
        self.ax_wave = self.figure.add_subplot(2, 1, 1)
        self.ax_spec = self.figure.add_subplot(2, 1, 2)
        self.ax_wave.set_facecolor(AX_BG)
        self.ax_spec.set_facecolor(AX_BG)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=10, pady=(5, 10)
        )

    def _refresh_labels(self):
        self.carrier_label.configure(
            text=f"Taşıyıcı Frekans: {self.synth.carrier_freq:.1f} Hz"
        )
        self.mod_freq_label.configure(
            text=f"Modülatör Frekans: {self.synth.mod_freq:.1f} Hz"
        )
        self.mod_index_label.configure(
            text=f"Modülasyon İndeksi: {self.synth.mod_index:.2f}"
        )
        self.volume_label.configure(text=f"Ses Seviyesi: {self.volume:.2f}")
        self.attack_label.configure(text=f"Attack: {self.attack:.3f} s")
        self.decay_label.configure(text=f"Decay: {self.decay:.3f} s")
        self.sustain_label.configure(text=f"Sustain Level: {self.sustain_level:.2f}")
        self.release_label.configure(text=f"Release: {self.release:.3f} s")

    def _on_carrier_change(self, value):
        self.synth.carrier_freq = float(value)
        self.carrier_label.configure(text=f"Taşıyıcı Frekans: {value:.1f} Hz")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_mod_freq_change(self, value):
        self.synth.mod_freq = float(value)
        self.mod_freq_label.configure(text=f"Modülatör Frekans: {value:.1f} Hz")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_mod_index_change(self, value):
        self.synth.mod_index = float(value)
        self.mod_index_label.configure(text=f"Modülasyon İndeksi: {value:.2f}")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_volume_change(self, value):
        self.volume = float(value)
        self.synth.volume = self.volume
        self.volume_label.configure(text=f"Ses Seviyesi: {value:.2f}")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_attack_change(self, value):
        self.attack = float(value)
        self.attack_label.configure(text=f"Attack: {value:.3f} s")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_decay_change(self, value):
        self.decay = float(value)
        self.decay_label.configure(text=f"Decay: {value:.3f} s")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_sustain_change(self, value):
        self.sustain_level = float(value)
        self.sustain_label.configure(text=f"Sustain Level: {value:.2f}")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_release_change(self, value):
        self.release = float(value)
        self.release_label.configure(text=f"Release: {value:.3f} s")
        if not self._applying_preset:
            self.preset_menu.set("Manuel")
            self._update_plots()

    def _on_waveform_change(self, label):
        self.synth.mod_waveform = WAVEFORM_LABELS.get(label, "sine")
        if not self._applying_preset:
            self._update_plots()

    def _on_preset_selected(self, preset_name):
        params = PRESETS.get(preset_name)
        if params is None:
            return
        carrier, mod_freq, mod_index, attack, decay, sustain, release = params

        self._applying_preset = True
        try:
            self.synth.carrier_freq = carrier
            self.synth.mod_freq = mod_freq
            self.synth.mod_index = mod_index
            self.attack = attack
            self.decay = decay
            self.sustain_level = sustain
            self.release = release

            self.carrier_slider.set(carrier)
            self.mod_freq_slider.set(mod_freq)
            self.mod_index_slider.set(mod_index)
            self.attack_slider.set(attack)
            self.decay_slider.set(decay)
            self.sustain_slider.set(sustain)
            self.release_slider.set(release)

            self._refresh_labels()
        finally:
            self._applying_preset = False

        self._update_plots()

    def _render_offline(self, duration):
        return generate_fm_sound(
            self.synth.carrier_freq,
            self.synth.mod_freq,
            self.synth.mod_index,
            duration,
            SAMPLE_RATE,
            attack=self.attack,
            decay=self.decay,
            sustain_level=self.sustain_level,
            release=self.release,
            volume=self.volume,
            mod_waveform=self.synth.mod_waveform,
        )

    def play(self):
        self.player.start()
        self._start_live_display()

    def stop(self):
        self._stop_animation()
        self._stop_live_display()
        self.player.stop()

    def _save_wav(self):
        sig = self._render_offline(WAV_DURATION)
        sig_int16 = np.int16(np.clip(sig, -1.0, 1.0) * 32767)
        wavfile.write(WAV_FILENAME, SAMPLE_RATE, sig_int16)
        messagebox.showinfo(
            "Kayıt Başarılı",
            f"Ses {WAV_FILENAME} olarak kaydedildi.\n\n"
            f"Taşıyıcı: {self.synth.carrier_freq:.1f} Hz\n"
            f"Modülatör: {self.synth.mod_freq:.1f} Hz ({self.synth.mod_waveform})\n"
            f"Mod. İndeksi: {self.synth.mod_index:.2f}\n"
            f"Ses Seviyesi: {self.volume:.2f}\n"
            f"ADSR: {self.attack:.3f} / {self.decay:.3f} / "
            f"{self.sustain_level:.2f} / {self.release:.3f}\n"
            f"Süre: {WAV_DURATION:.1f} s",
        )

    def _show_analysis(self):
        sig = self._render_offline(ANALYSIS_DURATION)

        n_window = int(SAMPLE_RATE * WAVEFORM_WINDOW_MS / 1000)
        t_ms = np.arange(n_window) / SAMPLE_RATE * 1000.0

        freqs, t_spec, sxx = sp_signal.spectrogram(sig, fs=SAMPLE_RATE)
        sxx_db = 10.0 * np.log10(sxx + 1e-12)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.suptitle(
            f"FM Analizi — Taşıyıcı: {self.synth.carrier_freq:.1f} Hz, "
            f"Modülatör: {self.synth.mod_freq:.1f} Hz ({self.synth.mod_waveform}), "
            f"İndeks: {self.synth.mod_index:.2f}"
        )

        axes[0].plot(t_ms, sig[:n_window])
        axes[0].set_title("Dalga Formu (İlk 50 ms)")
        axes[0].set_xlabel("Zaman (ms)")
        axes[0].set_ylabel("Genlik")
        axes[0].grid(True, alpha=0.3)

        pcm = axes[1].pcolormesh(t_spec, freqs, sxx_db, shading="gouraud")
        axes[1].set_title("Spektrogram")
        axes[1].set_xlabel("Zaman (s)")
        axes[1].set_ylabel("Frekans (Hz)")
        fig.colorbar(pcm, ax=axes[1], label="Güç (dB)")

        plt.tight_layout()
        plt.show()

    def _update_plots(self):
        if self._plot_pending:
            return
        self._plot_pending = True
        self.after(PLOT_DEBOUNCE_MS, self._do_update_plots)

    def _do_update_plots(self):
        self._plot_pending = False

        if self._live_timer_id is not None:
            return

        sig = self._render_offline(PLOT_DURATION)

        n_window = int(SAMPLE_RATE * WAVEFORM_WINDOW_MS / 1000)
        t_ms = np.arange(n_window) / SAMPLE_RATE * 1000.0

        fft_vals = np.abs(np.fft.rfft(sig))
        fft_freqs = np.fft.rfftfreq(len(sig), d=1.0 / SAMPLE_RATE)

        self.ax_wave.clear()
        self.ax_wave.set_facecolor(AX_BG)
        self.ax_wave.plot(t_ms, sig[:n_window], color="#4aa8ff", linewidth=1.0)
        self.ax_wave.set_title("Dalga Formu (İlk 50 ms)")
        self.ax_wave.set_xlabel("Zaman (ms)")
        self.ax_wave.set_ylabel("Genlik")
        self.ax_wave.grid(True, alpha=0.3)

        self.ax_spec.clear()
        self.ax_spec.set_facecolor(AX_BG)
        self.ax_spec.plot(fft_freqs, fft_vals, color="#ff9b4a", linewidth=0.8)
        self.ax_spec.set_title("Frekans Spektrumu")
        self.ax_spec.set_xlabel("Frekans (Hz)")
        self.ax_spec.set_ylabel("Genlik")
        self.ax_spec.set_xlim(0, FFT_MAX_FREQ)
        self.ax_spec.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

    def _start_live_display(self):
        self._stop_live_display()
        self._live_update()

    def _stop_live_display(self):
        if self._live_timer_id is not None:
            try:
                self.after_cancel(self._live_timer_id)
            except Exception:
                pass
            self._live_timer_id = None

    def _live_update(self):
        block = self.synth.last_block
        if block is not None and len(block) > 0:
            n_window = min(int(SAMPLE_RATE * WAVEFORM_WINDOW_MS / 1000), len(block))
            t_ms = np.arange(n_window) / SAMPLE_RATE * 1000.0

            fft_vals = np.abs(np.fft.rfft(block))
            fft_freqs = np.fft.rfftfreq(len(block), d=1.0 / SAMPLE_RATE)

            self.ax_wave.clear()
            self.ax_wave.set_facecolor(AX_BG)
            self.ax_wave.plot(t_ms, block[:n_window], color="#4aa8ff", linewidth=1.0)
            self.ax_wave.set_title("🔴 Canlı Dalga Formu")
            self.ax_wave.set_xlabel("Zaman (ms)")
            self.ax_wave.set_ylabel("Genlik")
            self.ax_wave.grid(True, alpha=0.3)

            self.ax_spec.clear()
            self.ax_spec.set_facecolor(AX_BG)
            self.ax_spec.plot(fft_freqs, fft_vals, color="#ff9b4a", linewidth=0.8)
            self.ax_spec.set_title("🔴 Canlı Frekans Spektrumu")
            self.ax_spec.set_xlabel("Frekans (Hz)")
            self.ax_spec.set_ylabel("Genlik")
            self.ax_spec.set_xlim(0, FFT_MAX_FREQ)
            self.ax_spec.grid(True, alpha=0.3)

            self.figure.tight_layout()
            self.canvas.draw_idle()

        self._live_timer_id = self.after(LIVE_REFRESH_MS, self._live_update)

    def _start_animation(self):
        try:
            start = float(self.anim_start_entry.get())
            end = float(self.anim_end_entry.get())
            duration = float(self.anim_duration_entry.get())
        except ValueError:
            messagebox.showerror(
                "Geçersiz Değer",
                "Başlangıç, bitiş ve süre alanları sayısal olmalı.",
            )
            return

        if duration <= 0:
            messagebox.showerror("Geçersiz Süre", "Süre 0'dan büyük olmalı.")
            return

        param_name = self.anim_param_menu.get()
        if param_name not in ANIM_PARAMS:
            return

        if self.player.stream is None:
            self.play()

        self._stop_animation()

        self._anim_param = param_name
        self._anim_start_value = start
        self._anim_end_value = end
        self._anim_step = 0
        self._anim_total_steps = max(1, int(duration * 1000 / ANIM_TICK_MS))
        self._anim_tick()

    def _stop_animation(self):
        if self._anim_timer_id is not None:
            try:
                self.after_cancel(self._anim_timer_id)
            except Exception:
                pass
            self._anim_timer_id = None

    def _anim_tick(self):
        if self._anim_step > self._anim_total_steps:
            self._anim_timer_id = None
            return

        t = self._anim_step / self._anim_total_steps
        value = (
            self._anim_start_value
            + (self._anim_end_value - self._anim_start_value) * t
        )

        attr, slider_attr, label_attr, fmt = ANIM_PARAMS[self._anim_param]

        self._applying_preset = True
        try:
            setattr(self.synth, attr, value)
            getattr(self, slider_attr).set(value)
            getattr(self, label_attr).configure(text=fmt.format(value))
        finally:
            self._applying_preset = False

        self._anim_step += 1
        self._anim_timer_id = self.after(ANIM_TICK_MS, self._anim_tick)

    def _on_close(self):
        self._stop_animation()
        self._stop_live_display()
        try:
            self.player.stop()
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    app = FMSynthApp()
    app.mainloop()
