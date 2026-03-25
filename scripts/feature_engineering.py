import numpy as np

def extract_features(signal):
    return [
        np.mean(signal),
        np.std(signal),
        np.max(signal),
        np.min(signal),
    ]


def transform_dataset(X):
    return np.array([extract_features(x) for x in X])