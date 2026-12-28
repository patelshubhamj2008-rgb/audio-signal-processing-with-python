from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from save_play import load_audio
from waveform import make_sine


def plot_spectrum(audio, rate, title):
    window = np.hanning(len(audio))
    values = np.fft.rfft(audio * window)
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    amplitude = 2 * np.abs(values) / window.sum()

    plt.figure(figsize=(10, 4))
    plt.plot(freqs, 20 * np.log10(amplitude + 1e-12))
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("dB")
    plt.xlim(0, 5000)
    plt.ylim(-100, 0)


def plot_spectrogram(audio, rate):
    freqs, times, power = signal.spectrogram(
        audio,
        fs=rate,
        window="hann",
        nperseg=2048,
        noverlap=1536,
    )
    db = 10 * np.log10(power + 1e-12)

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(
        times,
        freqs,
        db,
        shading="auto",
        vmin=db.max() - 80,
    )
    plt.colorbar(label="dB")
    plt.ylim(0, 5000)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.title("Spectrogram")


def main():
    rate = 44100
    tones = make_sine(440, 1, rate) + make_sine(1000, 1, rate, 0.25)
    plot_spectrum(tones, rate, "Two tones")

    audio, rate = load_audio(Path("recordings") / "voice.wav")
    audio = audio.astype(np.float32) / 32768
    plot_spectrum(audio, rate, "My voice")
    plot_spectrogram(audio, rate)
    plt.show()


if __name__ == "__main__":
    main()