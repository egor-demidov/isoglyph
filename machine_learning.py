# hgI3_detector.py
import os
import math
import random
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

# ----------------------------
# 1) Isotope definitions
# ----------------------------
# Mercury isotopes (mass, natural abundance fraction)
# Values are approximate and intended for synthetic simulation (units: Da)
HG_ISOTOPES = [
    (195.965_83, 0.0015),  # ~196
    (197.966_76, 0.0997),  # ~198
    (198.968_28, 0.1687),  # ~199
    (199.968_31, 0.2310),  # ~200
    (200.970_28, 0.1318),  # ~201
    (201.970_64, 0.2986),  # ~202
    (203.973_48, 0.0687),  # ~204
]
# Iodine has a single stable isotope 127 that dominates (I-127)
I_ISOTOPES = [
    (126.904_47, 1.0),
]

# Compose HgI3 isotopologues (1 Hg + 3 I)
def generate_hgi3_isotopologues():
    isotopologues = []
    for mass_hg, ab_hg in HG_ISOTOPES:
        # each iodide contributes same single isotope mass; abundances multiply (1^3 = 1)
        mass = mass_hg + 3 * I_ISOTOPES[0][0]
        abundance = ab_hg * (I_ISOTOPES[0][1] ** 3)
        isotopologues.append((mass, abundance))
    # normalize abundances
    total = sum(ab for _, ab in isotopologues)
    isotopologues = [(m, ab / total) for (m, ab) in isotopologues]
    # sort by mass (monoisotopic = lightest)
    isotopologues.sort(key=lambda x: x[0])
    return isotopologues

HG_I3_ISOTOPES = generate_hgi3_isotopologues()

# Example: print(HG_I3_ISOTOPES)

# ----------------------------
# 2) Synthetic spectrum generator
# ----------------------------
def gaussian_peak(x, center, height, sigma):
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)

def generate_spectrum_window(
    center_mz,
    window_da=10.0,
    bin_width=0.01,
    instrument_fwhm_ppm=5.0,
    isotopologues=None,
    present=False,
    snr=20.0,
    n_spurious_peaks=30,
    overlap_probability=0.05,
):
    """
    Generate a binned spectral window centered at center_mz.
    - window_da: total width (half window on each side = window_da/2)
    - bin_width: Da per bin
    - instrument_fwhm_ppm: approximate resolving power expressed as FWHM in ppm at center_mz
    - isotopologues: list of (mass, rel_abundance) for the molecule if present
    - present: whether HgI3 is present
    - snr: signal-to-noise ratio (peak height vs baseline noise)
    - n_spurious_peaks: number of random peaks to add
    """
    half = window_da / 2.0
    mz_min = center_mz - half
    mz_max = center_mz + half
    bins = np.arange(mz_min, mz_max + bin_width, bin_width)
    intensities = np.zeros_like(bins)

    # Convert instrument FWHM (ppm) to sigma in Da at given m/z:
    # FWHM (Da) = center_mz * fwhm_ppm / 1e6
    fwhm_da = center_mz * instrument_fwhm_ppm / 1e6
    sigma = fwhm_da / (2.0 * np.sqrt(2.0 * math.log(2.0)))  # sigma in Da

    # Add isotopic peaks (if present)
    if present and isotopologues is not None:
        # scale heights so max peak equals some S (set peak heights relative to S)
        # S chosen so that peaks are visible above baseline noise
        S = 1.0
        for mass, rel_ab in isotopologues:
            mz_pos = mass  # already molecular mass (z=1)
            # only add peaks inside the window
            if mz_pos < mz_min - 5 * sigma or mz_pos > mz_max + 5 * sigma:
                continue
            height = S * rel_ab
            intensities += gaussian_peak(bins, mz_pos, height, sigma)

    # Add spurious random peaks (to simulate matrix, overlapped clusters)
    for _ in range(n_spurious_peaks):
        peak_mz = random.uniform(mz_min, mz_max)
        peak_height = 10 ** random.uniform(-3, 0)  # random in [1e-3, 1]
        intensities += gaussian_peak(bins, peak_mz, peak_height, sigma * random.uniform(0.8, 2.0))

    # Occasionally add overlapping isotopic-like triplets to negatives (hard negatives)
    if (not present) and random.random() < overlap_probability:
        # pick a random isotope-like center and make 2-4 small peaks spaced ~1 Da
        anchor = random.uniform(mz_min + 1.0, mz_max - 1.0)
        for j, rel in enumerate([0.6, 1.0, 0.4]):
            intensities += gaussian_peak(bins, anchor + j * 1.0, rel * 0.5, sigma * 1.2)

    # Add baseline noise (Gaussian)
    noise_level = np.max(intensities) / snr if np.max(intensities) > 0 else 1e-4
    noise = np.random.normal(0, noise_level, size=bins.shape)
    intensities += noise
    intensities[intensities < 0] = 0.0

    # Optionally normalize (we will log1p then scale)
    intensities = np.log1p(intensities)
    # scale to [0,1]
    if intensities.max() > 0:
        intensities = intensities / intensities.max()
    return bins, intensities

# ----------------------------
# 3) Dataset object
# ----------------------------
class HGI3Dataset(Dataset):
    def __init__(
        self,
        n_samples=2000,
        positive_fraction=0.5,
        center_mz=201.0 + 3 * 126.90447,  # approximate monoisotopic center for HgI3 (Hg~201 + 3*I)
        window_da=10.0,
        bin_width=0.01,
        instrument_fwhm_ppm=5.0,
        seed=42,
    ):
        random.seed(seed)
        np.random.seed(seed)
        self.n_samples = n_samples
        self.center_mz = center_mz
        self.window_da = window_da
        self.bin_width = bin_width
        self.instrument_fwhm_ppm = instrument_fwhm_ppm

        self.n_bins = int(round(window_da / bin_width)) + 1
        self.X = np.zeros((n_samples, 1, self.n_bins), dtype=np.float32)
        self.y = np.zeros((n_samples,), dtype=np.float32)

        n_pos = int(round(n_samples * positive_fraction))
        n_neg = n_samples - n_pos

        # create positives
        for i in range(n_pos):
            # random small m/z jitter to simulate calibration error
            mz_jitter = random.uniform(-0.2, 0.2)
            center = self.center_mz + mz_jitter
            _, spec = generate_spectrum_window(
                center_mz=center,
                window_da=self.window_da,
                bin_width=self.bin_width,
                instrument_fwhm_ppm=self.instrument_fwhm_ppm,
                isotopologues=HG_I3_ISOTOPES,
                present=True,
                snr=random.uniform(10.0, 60.0),
                n_spurious_peaks=random.randint(5, 50),
            )
            self.X[i, 0, :] = spec
            self.y[i] = 1.0

        # create negatives
        for i in range(n_pos, n_pos + n_neg):
            center = self.center_mz + random.uniform(-0.5 * self.window_da, 0.5 * self.window_da)
            _, spec = generate_spectrum_window(
                center_mz=center,
                window_da=self.window_da,
                bin_width=self.bin_width,
                instrument_fwhm_ppm=self.instrument_fwhm_ppm,
                isotopologues=HG_I3_ISOTOPES,
                present=False,
                snr=random.uniform(5.0, 80.0),
                n_spurious_peaks=random.randint(10, 80),
                overlap_probability=0.08,
            )
            self.X[i, 0, :] = spec
            self.y[i] = 0.0

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.float32)

# ----------------------------
# 4) Model (1D CNN)
# ----------------------------
class IsoDetectCNN(nn.Module):
    def __init__(self, input_bins):
        super(IsoDetectCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=9, padding=4)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=7, padding=3)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)
        # compute downsampled length after three pools
        L = input_bins
        L = L // 2  # pool1
        L = L // 2  # pool2
        L = L // 2  # pool3
        self.fc1 = nn.Linear(128 * max(1, L), 128)
        self.fc2 = nn.Linear(128, 1)  # single logit for BCEWithLogitsLoss

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(-1)  # logit

# ----------------------------
# 5) Training and evaluation
# ----------------------------
def train_and_evaluate(
    epochs=20,
    batch_size=64,
    lr=1e-3,
    n_samples=4000,
    positive_fraction=0.5,
    seed=42,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ds = HGI3Dataset(
        n_samples=n_samples,
        positive_fraction=positive_fraction,
        window_da=10.0,
        bin_width=0.01,
        seed=seed,
    )

    print(f'N bins: {ds.n_bins}')

    # split into train/val/test (80/10/10)
    n_train = int(0.8 * len(ds))
    n_val = int(0.1 * len(ds))
    n_test = len(ds) - n_train - n_val
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = IsoDetectCNN(input_bins=ds.n_bins).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for ep in range(1, epochs + 1):
        model.train()
        train_losses = []
        for Xb, yb in train_loader:
            Xb = Xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        avg_train_loss = np.mean(train_losses)

        # validation
        model.eval()
        val_losses = []
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for Xv, yv in val_loader:
                Xv = Xv.to(device)
                yv = yv.to(device)
                logits = model(Xv)
                loss = criterion(logits, yv)
                val_losses.append(loss.item())
                all_logits.append(logits.cpu().numpy())
                all_labels.append(yv.cpu().numpy())
        avg_val_loss = np.mean(val_losses)
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        val_probs = 1 / (1 + np.exp(-all_logits))
        try:
            val_auc = roc_auc_score(all_labels, val_probs)
        except Exception:
            val_auc = 0.0

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_auc"].append(val_auc)

        print(f"Epoch {ep:02d}/{epochs}  train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}  val_auc={val_auc:.4f}")

        # checkpoint
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), "best_hgi3_detector.pth")

    # final test evaluation
    model.load_state_dict(torch.load("best_hgi3_detector.pth"))
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for Xt, yt in test_loader:
            Xt = Xt.to(device)
            yt = yt.to(device)
            logits = model(Xt)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(yt.cpu().numpy())
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)
    probs = 1 / (1 + np.exp(-all_logits))
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(all_labels, preds)
    prec = precision_score(all_labels, preds, zero_division=0)
    rec = recall_score(all_labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, probs)
    except Exception:
        auc = 0.0

    print("=" * 40)
    print("Test results:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"AUC:       {auc:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(all_labels, preds))

    # Plot train/val loss and val AUC
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.legend()
    plt.title("Loss")
    plt.subplot(1, 2, 2)
    plt.plot(history["val_auc"], label="val_auc")
    plt.legend()
    plt.title("Val AUC")
    plt.tight_layout()
    plt.savefig("training_history.png")
    print("Saved training_history.png and best_hgi3_detector.pth")
    plt.show()

    return model, history

# ----------------------------
# 6) Run training when executed as script
# ----------------------------
if __name__ == "__main__":
    model, history = train_and_evaluate(
        epochs=20,
        batch_size=64,
        lr=1e-3,
        n_samples=6000,
        positive_fraction=0.5,
        seed=123,
    )
