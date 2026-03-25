import os
import numpy as np
from scipy.io import loadmat

def load_cwru_data(data_dir):
    X, y = [], []

    for label, folder in enumerate(os.listdir(data_dir)):
        folder_path = os.path.join(data_dir, folder)

        for file in os.listdir(folder_path):
            if file.endswith(".mat"):
                mat = loadmat(os.path.join(folder_path, file))

                # extract vibration signal (depends on dataset key)
                signal = None

                for key in mat.keys():
                    if key.endswith("DE_time"):
                        signal = mat[key].squeeze()
                        break

                if signal is None:
                    raise ValueError(f"No DE_time signal found in file")

                # segment signal
                segments = segment_signal(signal)

                X.extend(segments)
                y.extend([label] * len(segments))

    return np.array(X), np.array(y)


def segment_signal(signal, window_size=1024):
    return [
        signal[i:i+window_size]
        for i in range(0, len(signal)-window_size, window_size)
    ]