from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
import soundfile as sf

from record import record_audio
from save_play import save_audio, load_audio, play_audio
from waveform import plot_waveform
from spectrum import plot_spectrogram


class AudioRecorder:
    def __init__(self, path, sample_rate=44100, channels=1):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio = None            # nothing recorded or loaded yet

    def record(self, seconds=5):
        self.audio = record_audio(seconds, self.sample_rate, self.channels)

    def _check(self):
        if self.audio is None:
            raise RuntimeError("Record or load audio first")

    def save(self):
        self._check()
        save_audio(self.path, self.audio, self.sample_rate)
        print("Saved:", self.path)

    def load(self):
        self.audio, self.sample_rate = load_audio(self.path)
        print("Loaded:", self.path, f"({self.sample_rate} Hz)")

    def play(self):
        self._check()
        print("Playing...")
        play_audio(self.audio, self.sample_rate)

    def _samples(self):
        self._check()
        return self.audio.astype(np.float32).reshape(-1) / 32768

    def plot(self):
        samples = self._samples()
        plot_waveform(samples, self.sample_rate, "Waveform")
        plot_spectrogram(samples, self.sample_rate)
        plt.show()


def main():
    recorder = AudioRecorder("recordings/voice.wav")
    actions = {
        "r": recorder.record,
        "s": recorder.save,
        "l": recorder.load,
        "p": recorder.play,
        "g": recorder.plot,
    }

    while True:
        choice = input("r=record s=save l=load p=play g=graphs q=quit: ").strip().lower()
        if choice == "q":
            break
        if choice not in actions:
            print("Unknown choice")
            continue
        try:
            actions[choice]()
        except (RuntimeError, OSError, sd.PortAudioError, sf.LibsndfileError) as error:
            print("Error:", error)


if __name__ == "__main__":
    main()