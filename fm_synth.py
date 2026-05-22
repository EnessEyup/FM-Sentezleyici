import numpy as np


def _modulator_shape(phase, waveform):
    two_pi = 2.0 * np.pi
    if waveform == "square":
        return np.sign(np.sin(phase))
    if waveform == "sawtooth":
        return (phase % two_pi) / np.pi - 1.0
    if waveform == "triangle":
        return 2.0 * np.abs((phase % two_pi) / np.pi - 1.0) - 1.0
    return np.sin(phase)


def generate_adsr_envelope(
    num_samples,
    attack,
    decay,
    sustain_level,
    release,
    sample_rate=44100,
):
    n_attack = int(attack * sample_rate)
    n_decay = int(decay * sample_rate)
    n_release = int(release * sample_rate)
    n_sustain = num_samples - n_attack - n_decay - n_release

    if n_sustain < 0:
        total = max(n_attack + n_decay + n_release, 1)
        scale = num_samples / total
        n_attack = int(n_attack * scale)
        n_decay = int(n_decay * scale)
        n_release = num_samples - n_attack - n_decay
        n_sustain = 0

    envelope = np.zeros(num_samples, dtype=np.float64)
    idx = 0
    if n_attack > 0:
        envelope[idx : idx + n_attack] = np.linspace(0.0, 1.0, n_attack)
        idx += n_attack
    if n_decay > 0:
        envelope[idx : idx + n_decay] = np.linspace(1.0, sustain_level, n_decay)
        idx += n_decay
    if n_sustain > 0:
        envelope[idx : idx + n_sustain] = sustain_level
        idx += n_sustain
    if n_release > 0:
        envelope[idx : idx + n_release] = np.linspace(sustain_level, 0.0, n_release)

    return envelope


def generate_fm_sound(
    carrier_freq,
    mod_freq,
    mod_index,
    duration,
    sample_rate=44100,
    attack=0.01,
    decay=0.1,
    sustain_level=0.7,
    release=0.2,
    volume=1.0,
    mod_waveform="sine",
):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    mod_phase = 2 * np.pi * mod_freq * t
    modulator = mod_index * _modulator_shape(mod_phase, mod_waveform)
    signal = np.sin(2 * np.pi * carrier_freq * t + modulator)
    envelope = generate_adsr_envelope(
        len(signal), attack, decay, sustain_level, release, sample_rate
    )
    return signal * envelope * volume


class FMSynthesizer:
    def __init__(
        self,
        carrier_freq=440.0,
        mod_freq=220.0,
        mod_index=5.0,
        sample_rate=44100,
    ):
        self.carrier_freq = carrier_freq
        self.mod_freq = mod_freq
        self.mod_index = mod_index
        self.sample_rate = sample_rate
        self.volume = 1.0
        self.mod_waveform = "sine"
        self.phase_carrier = 0.0
        self.phase_mod = 0.0
        self.last_block = None

    def generate_block(self, num_frames):
        sr = self.sample_rate
        two_pi = 2.0 * np.pi
        n = np.arange(num_frames, dtype=np.float64)

        carrier_inc = two_pi * self.carrier_freq / sr
        mod_inc = two_pi * self.mod_freq / sr

        phase_c = self.phase_carrier + carrier_inc * n
        phase_m = self.phase_mod + mod_inc * n

        mod_shape = _modulator_shape(phase_m, self.mod_waveform)
        block = np.sin(phase_c + self.mod_index * mod_shape).astype(np.float32)
        block *= np.float32(self.volume)

        self.phase_carrier = (self.phase_carrier + carrier_inc * num_frames) % two_pi
        self.phase_mod = (self.phase_mod + mod_inc * num_frames) % two_pi

        self.last_block = block
        return block
