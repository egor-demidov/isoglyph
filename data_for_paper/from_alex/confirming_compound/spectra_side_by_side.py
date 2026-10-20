from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
import matplotlib.patheffects as pe


plt.rcParams.update({
    "font.size": 12,        # default text size
})

def get_numeric_value(summary_df, name):
    shift_rows = summary_df.index[
        summary_df.iloc[:, 0].astype(str).str.strip().eq(name)
    ]

    if len(shift_rows) == 0:
        raise ValueError(f"No '{name}' row found in the first sheet")

    shift = pd.to_numeric(
        summary_df.iloc[shift_rows[0], 1],
        errors="raise",
    )

    if np.isnan(shift):
        shift = 0.0

    return shift

def load_data(path: Path, mz_range=None):
    summary_df = pd.read_excel(
        path,
        sheet_name=0,
        header=None,
    )

    # Extract shift from the first sheet
    shift = get_numeric_value(summary_df, 'Shift')
    weighted_score = get_numeric_value(summary_df, 'Weighted score')
    scaling_factor = get_numeric_value(summary_df, 'Scaling factor')
    background = get_numeric_value(summary_df, 'Background signal')
    tolerance = get_numeric_value(summary_df, 'Tolerance, amu')

    # Read spectra
    df = pd.read_excel(
        path,
        sheet_name="Spectra",
        header=[0, 1],  # Row 1: spectrum name; row 2: m/z or intensity
    )


    def read_spectrum(df: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Extract one spectrum and remove rows with missing values."""
        spectrum = (
            df[name][["m/z", "intensity"]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )

        mz = spectrum["m/z"].to_numpy(dtype=float)
        intensity = spectrum["intensity"].to_numpy(dtype=float)

        return mz, intensity


    experimental_mz, experimental_intensity = read_spectrum(
        df, "Full experimental spectrum"
    )

    theoretical_mz, theoretical_intensity = read_spectrum(
        df, "Full theoretical spectrum"
    )

    matched_theoretical_mz, matched_theoretical_intensity = read_spectrum(
        df, "Matched theoretical spectrum"
    )

    matched_experimental_mz, matched_experimental_intensity = read_spectrum(
        df, "Matched experimental spectrum"
    )

    if not mz_range is None:
        mz_min, mz_max = mz_range
        mask =  (mz_min <= experimental_mz) & (experimental_mz <= mz_max)
        experimental_mz = experimental_mz[mask]
        experimental_intensity = experimental_intensity[mask]

    data = {
        'experimental_mz': experimental_mz,
        'experimental_intensity': experimental_intensity,
        'theoretical_mz': theoretical_mz,
        'theoretical_intensity': theoretical_intensity,
        'matched_theoretical_mz': matched_theoretical_mz,
        'matched_theoretical_intensity': matched_theoretical_intensity,
        'matched_experimental_mz': matched_experimental_mz,
        'matched_experimental_intensity': matched_experimental_intensity,
        'shift': shift,
        'weighted_score': weighted_score,
        'scaling_factor': scaling_factor,
        'background': background,
        'tolerance': tolerance
    }

    return data

xmin, xhi = (575, 588)
peak_to_examine = 5

HgI3_weak_data = load_data("891(1.258)_processed.xlsx", (xmin, xhi))

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.vlines(HgI3_weak_data['theoretical_mz'], [0], HgI3_weak_data['theoretical_intensity'] / HgI3_weak_data['scaling_factor'], color='tab:blue')
ax.vlines(HgI3_weak_data['experimental_mz'], [0], -HgI3_weak_data['experimental_intensity'], color='tab:red')
# for val in HgI3_weak_data['matched_experimental_mz']:
#     ax.axvline(val, color='gold', linewidth=4, alpha=0.4)
ax.axhline(0, ls='-', color='k', linewidth=0.5)

ymin, ymax = ax.get_ylim()
ymin = min(ymin, -ymax)
ymax = max(ymax, -ymin)
ax.set_ylim((ymin, ymax))
ax.set_xlim((xmin, xhi))
ax.set_yticks([])
ax.set_xticks([])

fig2, ax2 = plt.subplots(figsize=((1.2, 4.8)))
tolerance_mask = ((HgI3_weak_data['experimental_mz'] >= HgI3_weak_data['theoretical_mz'][peak_to_examine] - 0.5 * HgI3_weak_data['tolerance']) &
    (HgI3_weak_data['experimental_mz'] <= HgI3_weak_data['theoretical_mz'][peak_to_examine] + 0.5 * HgI3_weak_data['tolerance']))
ax2.vlines(HgI3_weak_data['theoretical_mz'][peak_to_examine], [0], HgI3_weak_data['theoretical_intensity'][peak_to_examine] / HgI3_weak_data['scaling_factor'], color='tab:blue')
ax2.vlines(HgI3_weak_data['experimental_mz'][tolerance_mask], [0], -HgI3_weak_data['experimental_intensity'][tolerance_mask], color='tab:red')
ax2.axhline(0, ls='-', color='k', linewidth=0.5)

ymin, ymax = ax2.get_ylim()
ymin = min(ymin, -ymax)
ymax = max(ymax, -ymin)
ax2.set_ylim((ymin, ymax))
ax2.set_yticks([])
ax2.set_xticks([])

fig3, ax3 = plt.subplots(figsize=(6.4, 4.8))
ax3.set_box_aspect(1)
ax3.set_aspect('equal', adjustable='box')
ax3.plot(HgI3_weak_data['matched_theoretical_intensity'],
           (HgI3_weak_data['matched_experimental_intensity'] - HgI3_weak_data['background']) * HgI3_weak_data['scaling_factor'],
           'ok')
ax3.plot([0, 1.15], [0, 1.15], '--k')
ax3.set_xlim((-0.1, 1.25))
ax3.set_ylim((-0.1, 1.25))
ax3.set_yticks([])
ax3.set_xticks([])

fig.savefig('overlaid_spectra.pdf')
fig2.savefig('selected_peak.pdf')
fig3.savefig('parity_plot.pdf')

plt.show()

