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
    print("\nMicrophones:")
    for name in find_microphones():
        print("-", name)
    print("\nTotal microphones found:", count_microphones())


if __name__ == "__main__":
    main()