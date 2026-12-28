from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

from save_play import load_audio
from filters import high_pass, reduce_noise
from mel import make_mel, plot_mel


def peak_normalize(audio, target=0.9):
    """Scale audio so its loudest sample hits `target`."""
    peak = np.abs(audio).max()
    if peak == 0:
        return audio
    return audio * (target / peak)


def standardize(features):
    """Standardize each feature row across time to mean 0 and std 1."""
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True)
    return (features - mean) / (std + 1e-8)


def main():
    path = Path("recordings") / "voice.wav"

    try:
        # 1. Load audio and convert int16 samples to 1D float32 in [-1, 1]
        audio, rate = load_audio(path)
    except FileNotFoundError as error:
        print("Error:", error)
        print("Record and save recordings/voice.wav using app.py first.")
        return

    audio = audio.astype(np.float32).reshape(-1) / 32768.0

    try:
        # 2. Clean low rumble + steady background noise, then normalize volume
        audio = high_pass(audio, rate)
        audio = reduce_noise(audio, rate)
    except ValueError as error:
        print("Error:", error)
        return

    audio = peak_normalize(audio).astype(np.float32)

    # 3. Extract log-mel spectrogram (80 bands) and MFCCs (13 coefficients)
    mel_db = make_mel(audio, rate)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=13)
    mfcc_std = standardize(mfcc)

    print("Mel shape:", mel_db.shape)
    print("MFCC shape:", mfcc.shape)
    print(f"Normalized peak: {np.abs(audio).max():.2f}")

    # 4. Plot Mel spectrogram
    plot_mel(mel_db, rate)
    plt.tight_layout()

    # 5. Plot standardized MFCCs
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mfcc_std,
        sr=rate,
        hop_length=512,
        x_axis="time",
    )
    plt.yticks(range(mfcc_std.shape[0]))
    plt.ylabel("MFCC coefficient")
    plt.colorbar(label="Standardized value")
    plt.title("MFCC (standardized)")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()