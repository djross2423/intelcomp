import librosa
import numpy as np
import matplotlib.pyplot as plt

# Load vocal
y, sr = librosa.load("vocal.wav", sr=None)

# Mel spectrogram
mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=128,
    fmax=20000
)

mel_db = librosa.power_to_db(mel)

# Mel frequencies
mel_freqs = librosa.mel_frequencies(
    n_mels=128,
    fmin=0,
    fmax=20000
)

# Frequency regions
bands = {
    "Low": (0, 300),
    "LowMid": (300, 1000),
    "Mid": (1000, 3000),
    "Presence": (3000, 6000),
    "Air": (6000, 20000)
}

results = {}

for name, (f_low, f_high) in bands.items():

    idx = np.where(
        (mel_freqs >= f_low) &
        (mel_freqs < f_high)
    )[0]

    results[name] = np.mean(
        mel_db[idx, :],
        axis=0
    )

reference = {}

for name in results:

    reference[name] = np.mean(results[name])

    print("\nREFERENCE VOCAL PROFILE\n")

for name in reference:
    print(
        name,
        round(reference[name], 2),
        "dB"
    )

# Time axis
times = librosa.frames_to_time(
    np.arange(mel_db.shape[1]),
    sr=sr
)

presence = results["Presence"]

avg_presence = np.mean(presence)

presence_dev = presence - avg_presence

threshold = 10

gain_reduction = np.maximum(
    0,
    presence_dev - threshold
)

smoothed = np.zeros_like(gain_reduction)

attack = 0.30
release = 0.03

for i in range(1, len(gain_reduction)):

    target = gain_reduction[i]

    if target > smoothed[i-1]:
        coeff = attack
    else:
        coeff = release

    smoothed[i] = (
        smoothed[i-1]
        + coeff * (target - smoothed[i-1])
    )
    
# Plot
plt.figure(figsize=(14,8))

plt.plot(
    times,
    gain_reduction,
    alpha=0.4,
    label="Raw Detector"
)

plt.plot(
    times,
    smoothed,
    linewidth=2,
    label="Smoothed Detector"
)

plt.axhline(
    threshold,
    linestyle='--',
    label='Threshold'
)

plt.title("Smoothed Compressor Detector")

plt.xlabel("Time (s)")
plt.ylabel("dB")

plt.legend()
plt.grid(True)

plt.show()
