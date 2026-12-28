from pathlib import Path
import sounddevice as sd
import soundfile as sf
from record import record_audio, SAMPLE_RATE, DURATION, CHANNELS


def save_audio(path, audio, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate, subtype="PCM_16")


def load_audio(path):
    if not path.exists():
        raise FileNotFoundError(f"No file at {path}")
    return sf.read(path, dtype="int16")   # returns (audio, sample_rate)


def play_audio(audio, sample_rate):
    sd.play(audio, sample_rate)
    sd.wait()


def main():
    path = Path("recordings") / "voice.wav"
    try:
        audio = record_audio(DURATION, SAMPLE_RATE, CHANNELS)
        save_audio(path, audio, SAMPLE_RATE)
        print(f"Saved: {path} ({path.stat().st_size} bytes)")

        loaded, rate = load_audio(path)
        print(f"Loaded shape: {loaded.shape}, sample rate: {rate} Hz")

        print("Playing...")
        play_audio(loaded, rate)
        print("Playback finished")
    except sd.PortAudioError as error:
        print("Audio device problem:", error)
    except (OSError, sf.LibsndfileError) as error:
        print("File problem:", error)


if __name__ == "__main__":
    main()