from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from save_play import load_audio


def make_mel(audio, rate, n_mels=80):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=rate,
        n_fft=2048,
        hop_length=512,
        n_mels=n_mels,
    )
    return librosa.power_to_db(mel, ref=np.max)


def plot_mel(mel_db, rate):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mel_db,
        sr=rate,
        hop_length=512,
        x_axis="time",
        y_axis="mel",
    )
    plt.colorbar(label="dB")
    plt.title("Mel spectrogram")


def main():
    path = Path("recordings") / "voice.wav"
    audio, rate = load_audio(path)
    audio = audio.astype(np.float32).reshape(-1) / 32768

    mel_db = make_mel(audio, rate)
    print("Shape:", mel_db.shape)
    plot_mel(mel_db, rate)
    plt.show()


if __name__ == "__main__":
    main()