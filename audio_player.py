import sounddevice as sd


class StreamPlayer:
    def __init__(self, synth, sample_rate=44100, block_size=1024):
        self.synth = synth
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.stream = None

    def _callback(self, outdata, frames, time, status):
        try:
            outdata[:, 0] = self.synth.generate_block(frames)
        except Exception:
            outdata.fill(0)

    def start(self):
        if self.stream is not None:
            return
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()

    def stop(self):
        if self.stream is None:
            return
        self.stream.stop()
        self.stream.close()
        self.stream = None
