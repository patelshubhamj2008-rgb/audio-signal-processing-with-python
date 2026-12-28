from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from save_play import load_audio, save_audio, play_audio
from spectrum import plot_spectrogram


def high_pass(audio, rate, cutoff=80, order=4):
    sos = signal.butter(order, cutoff, btype="highpass", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, audio)


def reduce_noise(audio, rate, noise_seconds=0.5):
    f, t, z = signal.stft(audio, fs=rate, nperseg=1024)
    strength = np.abs(z)

    noise_slice = strength[:, t < noise_seconds]
    if noise_slice.shape[1] == 0:
        raise ValueError("Recording is too short to measure background noise")

    noise = noise_slice.mean(axis=1, keepdims=True)
    cleaned = np.maximum(strength - noise, 0.05 * strength)
    z_clean = cleaned * np.exp(1j * np.angle(z))
    _, result = signal.istft(z_clean, fs=rate, nperseg=1024)
    return result[:len(audio)]


def main():
    input_path = Path("recordings") / "voice.wav"
    output_path = Path("recordings") / "clean.wav"

    audio, rate = load_audio(input_path)
    audio = audio.astype(np.float32).reshape(-1) / 32768
    print(f"Loaded: {input_path} ({rate} Hz, {len(audio) / rate:.2f} sec)")

    print("Filtering and reducing noise...")
    filtered = high_pass(audio, rate)
    clean = reduce_noise(filtered, rate)
    clean = np.clip(clean, -1.0, 1.0).astype(np.float32)

    save_audio(output_path, clean, rate)
    print(f"Saved: {output_path}")

    print("Playing: Original")
    play_audio(audio, rate)
    print("Playing: Cleaned")
    play_audio(clean, rate)

    plot_spectrogram(audio, rate)
    plt.title("Original (Before Cleaning)")
    plot_spectrogram(clean, rate)
    plt.title("Cleaned (After Cleaning)")
    plt.show()


if __name__ == "__main__":
    main()