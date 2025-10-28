import numpy as np
import torch
from machine_learning import IsoDetectCNN  # adjust path if needed
import matplotlib.pyplot as plt


def simulate_test_spectrum(include_hgi3=True, bins=4096):
    """
    Simulates a toy mass spectrum.
    Replace this with code that loads your real (mz, intensity) data.
    """
    mz = np.linspace(100, 1000, bins)
    intensity = np.random.random(bins) * 0.15  # baseline noise

    if include_hgi3:
        # Simulated HgI3 isotopic pattern around 500 m/z
        peaks = [498.9, 500.0, 501.1, 502.2]
        pattern = [1.0, 0.8, 0.4, 0.2]
        for p, amp in zip(peaks, pattern):
            idx = np.argmin(np.abs(mz - p))
            intensity[idx] += amp

    return mz, intensity


def preprocess_spectrum(mz, intensity, mz_min=100, mz_max=1000, bins=4096):
    """
    Converts (mz, intensity) arrays into a fixed-length normalized vector.
    Returns shape (1, 1, bins) for PyTorch CNN input.
    """
    # Clip to range
    mask = (mz >= mz_min) & (mz <= mz_max)
    mz = mz[mask]
    intensity = intensity[mask]

    # Bin intensities
    hist, _ = np.histogram(mz, bins=bins, range=(mz_min, mz_max), weights=intensity)
    if np.max(hist) > 0:
        hist = hist / np.max(hist)

    # Convert to tensor shape (batch, channels, length)
    hist = hist.reshape(1, 1, bins)
    return hist.astype(np.float32)

# Load model
input_bins = 1001
model = IsoDetectCNN(input_bins=input_bins)
model.load_state_dict(torch.load("best_hgi3_detector.pth", map_location=torch.device("cpu")))
model.eval()

# Preprocess spectrum
mz, intensity = simulate_test_spectrum(include_hgi3=True)
input_data = preprocess_spectrum(mz, intensity, bins=input_bins)
input_tensor = torch.tensor(input_data, dtype=torch.float32)

plt.vlines(mz, [0], intensity)
plt.vlines([498.9, 500.0, 501.1, 502.2], [0], [1.0, 0.8, 0.4, 0.2], colors='red')
plt.xlim([490, 510])
plt.show()

# Predict
with torch.no_grad():
    output = model(input_tensor)

# Convert to probability
prediction = torch.sigmoid(output).item()
present = prediction > 0.5

print(f"Predicted probability of HgI₃ pattern: {prediction:.3f}")
print("Result:", "✅ Present" if present else "❌ Not present")
