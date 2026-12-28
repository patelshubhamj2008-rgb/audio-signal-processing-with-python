import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
DURATION = 5
CHANNELS = 1


def record_audio(seconds, sample_rate, channels):
    frames = int(seconds * sample_rate)
    print("Recording... speak now")
    audio = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=channels,
        dtype="int16",
    )
    sd.wait()
    print("Done")
    return audio


def show_info(audio):
    print("Shape:", audio.shape)      # (frames, channels)
    print("Type:", audio.dtype)
    print("Bytes:", audio.nbytes)
    print("First 10:", audio[:10, 0])


def show_loudness(audio, chunk_size=4410):
    for start in range(0, len(audio), chunk_size):
        chunk = audio[start:start + chunk_size]
        peak = np.abs(chunk.astype(np.int32)).max()
        print("#" * int(peak // 1000))


def main():
    audio = record_audio(DURATION, SAMPLE_RATE, CHANNELS)
    show_info(audio)
    show_loudness(audio)


if __name__ == "__main__":
    main()