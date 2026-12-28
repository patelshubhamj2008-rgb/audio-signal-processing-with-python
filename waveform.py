from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from save_play import load_audio


def make_sine(frequency, seconds, sample_rate, amplitude=0.5):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * t)


def plot_waveform(audio, sample_rate, title):
    t = np.arange(len(audio)) / sample_rate
    plt.figure(figsize=(10, 4))
    plt.plot(t, audio, linewidth=0.8)
    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.ylim(-1, 1)
    plt.grid(True)


def main():
    rate = 44100
    tone = make_sine(440, 0.01, rate)
    plot_waveform(tone, rate, "440 Hz sine wave")

    audio, rate = load_audio(Path("recordings") / "voice.wav")
    audio = audio.astype(np.float32) / 32768
    print("Peak:", np.abs(audio).max())
    print("RMS:", np.sqrt(np.mean(audio ** 2)))
    plot_waveform(audio, rate, "My voice")

    plt.show()


if __name__ == "__main__":
    main()