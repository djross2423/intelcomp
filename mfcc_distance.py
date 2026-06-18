import librosa
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Configuration
INPUT_FILE = "vocal.wav"
N_MELS = 128
FMAX = 20000
ATTACK_TIME = 0.03  # seconds - attack should be fast
RELEASE_TIME = 0.30  # seconds - release should be slower
THRESHOLD = 10  # dB

# Check if input file exists
if not os.path.exists(INPUT_FILE):
    print(f"Error: Input file '{INPUT_FILE}' not found.")
    print("Please provide a valid audio file.")
    sys.exit(1)

# Load vocal
y, sr = librosa.load(INPUT_FILE, sr=None)

# Mel spectrogram
mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=N_MELS,
    fmax=FMAX
)

mel_db = librosa.power_to_db(mel)

# Mel frequencies
mel_freqs = librosa.mel_frequencies(
    n_mels=N_MELS,
    fmin=0,
    fmax=FMAX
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

gain_reduction = np.maximum(
    0,
    presence_dev - THRESHOLD
)

smoothed = np.zeros_like(gain_reduction)

# Convert time constants to coefficients based on sample rate
# Using frame-based smoothing
attack_coeff = ATTACK_TIME * sr / mel_db.shape[1]
release_coeff = RELEASE_TIME * sr / mel_db.shape[1]

# Ensure coefficients are in valid range (0, 1]
attack_coeff = min(1.0, max(0.01, attack_coeff))
release_coeff = min(1.0, max(0.01, release_coeff))

for i in range(1, len(gain_reduction)):
    target = gain_reduction[i]

    if target > smoothed[i-1]:
        coeff = attack_coeff
    else:
        coeff = release_coeff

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
    THRESHOLD,
    linestyle='--',
    label='Threshold'
)

plt.title("Smoothed Compressor Detector")

plt.xlabel("Time (s)")
plt.ylabel("Gain Reduction (dB)")

plt.legend()
plt.grid(True)

plt.show()
