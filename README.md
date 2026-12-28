# Voice Recorder and Audio Analyzer (Python)

A learning project that records your voice, saves it as a WAV file, plays it back, shows its waveform and spectrogram, reduces noise, and creates mel spectrogram and MFCC features.

**Stuck?** Jump to [Troubleshooting](#troubleshooting).

## Contents

1. [Setup](#1-setup)
2. [Project structure](#2-project-structure)
3. [Words you need to know](#3-words-you-need-to-know)
4. [check_setup.py](#4-check_setuppy)
5. [record.py](#5-recordpy)
6. [save_play.py](#6-save_playpy)
7. [waveform.py](#7-waveformpy)
8. [spectrum.py](#8-spectrumpy)
9. [app.py](#9-apppy)
10. [filters.py](#10-filterspy)
11. [mel.py](#11-melpy)
12. [features.py](#12-featurespy)
13. [Troubleshooting](#troubleshooting)
14. [Further reading](#further-reading)

---

## 1. Setup

You need Python 3 and a microphone.

**Step 1: check Python.**

```bash
python --version      # on Mac/Linux use: python3 --version
```

**Step 2: create the project folder and a virtual environment** (a separate box of libraries for this project).

```bash
mkdir voice_recorder
cd voice_recorder
python -m venv venv   # on Mac/Linux use: python3 -m venv venv
```

**Step 3: activate it.** Do this every time you open a new terminal.

```bash
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux
```

You should see `(venv)` at the start of the line.

**Step 4: install the libraries.**

```bash
pip install numpy sounddevice soundfile matplotlib scipy librosa
```

On Ubuntu/Debian Linux, also run `sudo apt install libportaudio2`.

| Library | Its job |
|---|---|
| numpy | Stores sound as numbers and does math on them |
| sounddevice | Records and plays audio |
| soundfile | Reads and writes WAV files |
| matplotlib | Draws graphs |
| scipy | Filters, STFT and spectrograms |
| librosa | Mel spectrograms and MFCCs |

## 2. Project structure

Keep all `.py` files in the same folder, **outside** `venv`.

```text
voice_recorder/
├── venv/
├── check_setup.py   # tests the installation
├── record.py        # records from the mic
├── save_play.py     # saves, loads and plays WAV files
├── waveform.py      # waveform and sine waves
├── spectrum.py      # FFT and spectrogram
├── app.py           # menu program (main app)
├── filters.py       # noise reduction
├── mel.py           # mel spectrogram
├── features.py      # normalization and MFCC
└── recordings/      # created automatically
```

The files import each other, so create them **in the order below** and do not rename them.

| File | Needs these project files |
|---|---|
| `record.py` | none |
| `save_play.py` | `record` |
| `waveform.py` | `save_play` |
| `spectrum.py` | `save_play`, `waveform` |
| `app.py` | `record`, `save_play`, `waveform`, `spectrum` |
| `filters.py` | `save_play`, `spectrum` |
| `mel.py` | `save_play` |
| `features.py` | `save_play`, `filters`, `mel` |

**Quick start** once all files exist:

```bash
python app.py
```

Then press `r` (record), `s` (save), `p` (play), `g` (graphs), `q` (quit).

## 3. Words you need to know

| Word | Meaning |
|---|---|
| Sample | One measurement of the sound wave |
| Sampling rate | Samples per second (we use 44,100 Hz) |
| Amplitude | How far the wave swings; bigger is louder |
| Frequency | Repeats per second (Hz); higher is higher pitched |
| PCM | Raw sample values stored one after another |
| `int16` | 16-bit whole numbers, -32,768 to 32,767 |
| Mono / stereo | 1 channel / 2 channels |
| Frame | One sample from every channel at the same instant |
| FFT | Fast method to find which frequencies are in a sound |
| STFT | FFT on many short overlapping chunks |
| Spectrogram | Picture of frequency (up) over time (across) |

---

## 4. check_setup.py

**Purpose:** confirms the libraries work and lists your microphones.

```python
import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib
import scipy


def show_versions():
    for library in (np, sd, sf, matplotlib, scipy):
        print(library.__name__, library.__version__)


def find_microphones():
    microphones = []
    for device in sd.query_devices():
        if device["max_input_channels"] > 0:
            microphones.append(device["name"])
    return microphones


def count_microphones():
    return len(find_microphones())


def main():
    show_versions()
    print("Microphones:", count_microphones())
    for name in find_microphones():
        print("-", name)


if __name__ == "__main__":
    main()
```

**How it works**

1. `show_versions` loops over the libraries and prints each version.
2. `sd.query_devices()` lists audio devices. Those with input channels can record.
3. `count_microphones` uses `len()` to count them.

**Run:** `python check_setup.py`
**Expected:** five version lines, then at least one microphone. One physical mic can appear more than once.

## 5. record.py

**Purpose:** records 5 seconds and shows information about the recording.

```python
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
DURATION = 5
CHANNELS = 1


def record_audio(seconds, sample_rate, channels):
    frames = int(seconds * sample_rate)
    print("Recording... speak now")
    audio = sd.rec(frames, samplerate=sample_rate,
                   channels=channels, dtype="int16")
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


if __name__ == "__main__":
    audio = record_audio(DURATION, SAMPLE_RATE, CHANNELS)
    show_info(audio)
    show_loudness(audio)
```

**How it works**

1. `frames = seconds × sample_rate`, so 5 × 44,100 = 220,500.
2. `sd.rec` starts recording and moves on at once; `sd.wait()` waits for it to finish.
3. `show_loudness` draws one bar for every 0.1 second. It converts to `int32` because +32,768 does not fit in `int16`.
4. The `if __name__ == "__main__":` guard stops a recording from starting when another file imports this one.

**Run:** `python record.py`
**Expected:** shape `(220500, 1)`, type `int16`, 441,000 bytes, and longer bars when you speak. This file does not save anything.

## 6. save_play.py

**Purpose:** records, saves to `recordings/voice.wav`, loads it and plays it.

```python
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
    return sf.read(path, dtype="int16")   # (audio, sample_rate)


def play_audio(audio, sample_rate):
    sd.play(audio, sample_rate)
    sd.wait()


def main():
    path = Path("recordings") / "voice.wav"
    try:
        audio = record_audio(DURATION, SAMPLE_RATE, CHANNELS)
        save_audio(path, audio, SAMPLE_RATE)
        loaded, rate = load_audio(path)
        print("Playing...")
        play_audio(loaded, rate)
    except sd.PortAudioError as error:
        print("Audio device problem:", error)
    except (OSError, sf.LibsndfileError) as error:
        print("File problem:", error)


if __name__ == "__main__":
    main()
```

**How it works**

1. `save_audio` creates the folder if missing, then writes a WAV file. The header stores the sampling rate and channels.
2. `load_audio` returns two things: the samples and the sampling rate.
3. `try` / `except` shows a message for device or file errors instead of crashing.

**Run:** `python save_play.py`
**Expected:** you hear your voice, and `voice.wav` is about 441,044 bytes. **Each run overwrites it.**

## 7. waveform.py

**Purpose:** plots a test tone and the waveform of your recording. Needs `voice.wav`, so run `save_play.py` first.

```python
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
```

**How it works**

1. A sine wave is `y = A × sin(2π × f × t)`.
2. Dividing sample numbers by the rate turns them into seconds.
3. Dividing by 32,768 scales the audio to between -1 and 1.
4. Peak is the largest swing. RMS is the average strength.

**Run:** `python waveform.py`
**Expected:** two graph windows. The tone shows about 4.4 cycles.

## 8. spectrum.py

**Purpose:** shows which frequencies are present, and when. Needs `voice.wav`.

```python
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
        audio, fs=rate, window="hann",
        nperseg=2048, noverlap=1536)
    db = 10 * np.log10(power + 1e-12)

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(times, freqs, db, shading="auto",
                   vmin=db.max() - 80)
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
```

**How it works**

1. The Hann window fades the edges to zero to reduce spectral leakage (false energy in nearby frequencies).
2. `rfft` finds the frequencies; `rfftfreq` gives the frequency of each result.
3. Decibels (`20 × log10`) make very large and very small values readable. Adding `1e-12` avoids `log(0)`.
4. The spectrogram uses chunks of 2,048 samples that overlap by 1,536.

**Run:** `python spectrum.py`
**Expected:** peaks at 440 Hz (about -6 dB) and 1,000 Hz (about -12 dB), then your voice graphs. Only 0 to 5,000 Hz is shown.

## 9. app.py

**Purpose:** the main program, with everything in one `AudioRecorder` class.

```python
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
        self.audio = None            # nothing recorded yet

    def record(self, seconds=5):
        self.audio = record_audio(seconds, self.sample_rate,
                                  self.channels)

    def _check(self):
        if self.audio is None:
            raise RuntimeError("Record or load audio first")

    def save(self):
        self._check()
        save_audio(self.path, self.audio, self.sample_rate)

    def load(self):
        self.audio, self.sample_rate = load_audio(self.path)

    def play(self):
        self._check()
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
    actions = {"r": recorder.record, "s": recorder.save,
               "l": recorder.load, "p": recorder.play,
               "g": recorder.plot}

    while True:
        choice = input("r=record s=save l=load p=play g=graphs q=quit: ")
        if choice == "q":
            break
        if choice not in actions:
            print("Unknown choice")
            continue
        try:
            actions[choice]()
        except (RuntimeError, OSError, sd.PortAudioError,
                sf.LibsndfileError) as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
```

**How it works**

1. The object remembers the audio, sampling rate and file path.
2. `_check` stops you from saving or playing before there is audio.
3. The `actions` dictionary connects each letter to a method.
4. `reshape(-1)` turns the mono recording into a one-dimensional array.

**Run:** `python app.py`
**Note:** type lowercase letters. Close the graph windows to get the menu back.

## 10. filters.py

**Purpose:** reduces hum and background noise, then saves `clean.wav`.

**Before running:** record with `app.py` (`r`, then `s`) and **stay silent for the first second**.

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from save_play import load_audio, save_audio, play_audio
from spectrum import plot_spectrogram


def high_pass(audio, rate, cutoff=80, order=4):
    sos = signal.butter(order, cutoff, btype="highpass",
                        fs=rate, output="sos")
    return signal.sosfiltfilt(sos, audio)


def reduce_noise(audio, rate, noise_seconds=0.5):
    f, t, z = signal.stft(audio, fs=rate, nperseg=1024)
    strength = np.abs(z)
    noise = strength[:, t < noise_seconds].mean(axis=1, keepdims=True)
    cleaned = np.maximum(strength - noise, 0.05 * strength)
    z_clean = cleaned * np.exp(1j * np.angle(z))
    _, result = signal.istft(z_clean, fs=rate, nperseg=1024)
    return result[:len(audio)]


def main():
    audio, rate = load_audio(Path("recordings") / "voice.wav")
    audio = audio.astype(np.float32) / 32768

    clean = reduce_noise(high_pass(audio, rate), rate)
    clean = np.clip(clean, -1, 1)
    save_audio(Path("recordings") / "clean.wav", clean, rate)

    print("Original")
    play_audio(audio, rate)
    print("Cleaned")
    play_audio(clean, rate)

    plot_spectrogram(audio, rate)
    plot_spectrogram(clean, rate)
    plt.show()


if __name__ == "__main__":
    main()
```

**How it works**

1. `high_pass` removes frequencies below about 80 Hz (rumble and mains hum).
2. `reduce_noise` learns the noise from the first 0.5 seconds, then subtracts its average strength everywhere (spectral subtraction).
3. At least 5% of the original strength is kept, to reduce strange artifacts.
4. `np.clip` keeps samples between -1 and 1.

**Run:** `python filters.py`
**Expected:** quiet parts look darker in the second spectrogram. Each graph has its own color scale, so trust your ears too.

## 11. mel.py

**Purpose:** creates a mel spectrogram, which spaces frequencies closer to how humans hear.

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from save_play import load_audio


def make_mel(audio, rate, n_mels=80):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=rate, n_fft=2048,
        hop_length=512, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max)


def plot_mel(mel_db, rate):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel_db, sr=rate, hop_length=512,
                             x_axis="time", y_axis="mel")
    plt.colorbar(label="dB")
    plt.title("Mel spectrogram")


def main():
    audio, rate = load_audio(Path("recordings") / "voice.wav")
    audio = audio.astype(np.float32) / 32768
    mel_db = make_mel(audio, rate)
    print("Shape:", mel_db.shape)
    plot_mel(mel_db, rate)
    plt.show()


if __name__ == "__main__":
    main()
```

**How it works**

1. The audio is cut into chunks of 2,048 samples, moving 512 samples each time.
2. Each chunk's frequencies are grouped into 80 mel bands.
3. `power_to_db` converts to decibels; the strongest point becomes 0 dB.

**Run:** `python mel.py`
**Expected:** shape `(80, 431)` for 5 seconds (80 bands, 431 time frames).

## 12. features.py

**Purpose:** cleans the audio, normalizes it and extracts MFCCs (a short summary of each mel spectrum's shape).

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from save_play import load_audio
from filters import high_pass, reduce_noise
from mel import make_mel, plot_mel


def peak_normalize(audio, target=0.9):
    peak = np.abs(audio).max()
    return audio if peak == 0 else audio * target / peak


def standardize(features):
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True)
    return (features - mean) / (std + 1e-8)


def main():
    audio, rate = load_audio(Path("recordings") / "voice.wav")
    audio = audio.astype(np.float32) / 32768

    audio = reduce_noise(high_pass(audio, rate), rate)
    audio = peak_normalize(audio)

    mel_db = make_mel(audio, rate)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=13)
    print("Mel:", mel_db.shape, "MFCC:", mfcc.shape)

    plot_mel(mel_db, rate)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(standardize(mfcc), sr=rate,
                             hop_length=512, x_axis="time")
    plt.colorbar()
    plt.title("MFCC (standardized)")
    plt.show()


if __name__ == "__main__":
    main()
```

**How it works**

1. `peak_normalize` makes the loudest sample 0.9.
2. `mfcc` applies a DCT to the log-mel values and keeps 13 numbers per frame.
3. `standardize` gives each row a mean of 0 and a standard deviation of about 1.

**Run:** `python features.py`
**Expected:** `Mel: (80, 431) MFCC: (13, 431)` and two graphs.

---

## Troubleshooting

**First checks:** is `(venv)` showing? Are you inside the `voice_recorder` folder? Did you save the file? Read the **last line** of the error first.

### Installation

| Problem | Fix |
|---|---|
| `python` is not recognized / not found | Try `python3`, or `py` on Windows. Otherwise install Python and add it to PATH |
| PowerShell blocks activation | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `ModuleNotFoundError: No module named 'numpy'` (or another library) | Activate `venv`, then run `python -m pip install numpy sounddevice soundfile matplotlib scipy librosa` |
| `PortAudio library not found` | Linux: `sudo apt install libportaudio2` |

### Imports and files

| Problem | Fix |
|---|---|
| `No module named 'record'` (or `save_play`, etc.) | The file is missing, misspelled or in another folder |
| `ImportError: cannot import name ...` | The function name is misspelled, or that file is not saved |
| Recording starts when you run a different file | Add the `if __name__ == "__main__":` guard in `record.py` |
| `No file at recordings/voice.wav` | Run `save_play.py`, or use `r` then `s` in `app.py`. Run from the project folder |
| Strange import errors from a library | Do not name your own files `numpy.py`, `scipy.py`, `librosa.py`, etc. |
| `IndentationError` | Use 4 spaces. Methods must be indented inside `class AudioRecorder` |

### Microphone and sound

| Problem | Fix |
|---|---|
| Empty loudness bars or flat waveform | Allow microphone access in system settings, unmute the mic, move closer |
| Wrong microphone is used | List devices with `python -m sounddevice`, then set `sd.default.device = (input_number, output_number)` near the top of `record.py` and `save_play.py` |
| `Invalid sample rate` | Run `python -c "import sounddevice as sd; print(sd.query_devices(kind='input'))"`, check `default_samplerate`, and use it in `record.py` and in `AudioRecorder`'s `sample_rate` |
| `Invalid number of channels` | Use `CHANNELS = 1` |
| No playback | Check volume and the selected output device |

### Graphs and results

| Problem | Fix |
|---|---|
| Program seems frozen | A graph window is open (maybe behind other windows). Close it |
| No graph window appears (Linux) | Try `sudo apt install python3-tk` |
| Voice waveform looks tiny | Recording is quiet. Move closer or remove `plt.ylim(-1, 1)` |
| Cleaned voice sounds watery or weak | Stay silent at the start, or increase `0.05` to `0.15` in `reduce_noise` |
| Start of your speech disappears after cleaning | You spoke during the first 0.5 seconds. Record again |

### Still stuck?

When asking for help, share: your operating system, `python --version`, the command you ran, and the **full** error message.

## Further reading

- [The Scientist and Engineer's Guide to DSP](https://www.dspguide.com/) (free book)
- [Python virtual environments](https://docs.python.org/3/tutorial/venv.html)
- [Shannon (1949): sampling](https://doi.org/10.1109/JRPROC.1949.232969)
- [Cooley & Tukey (1965): FFT](https://doi.org/10.1090/S0025-5718-1965-0178586-1)
- [Harris (1978): windows](https://doi.org/10.1109/PROC.1978.10837)
- [Boll (1979): spectral subtraction](https://doi.org/10.1109/TASSP.1979.1163209)
- [Davis & Mermelstein (1980): MFCC](https://doi.org/10.1109/TASSP.1980.1163420)
- [McFee et al. (2015): librosa](https://doi.org/10.25080/Majora-7b98e3ed-003)
- [Purwins et al. (2019): deep learning for audio](https://arxiv.org/abs/1905.00078)