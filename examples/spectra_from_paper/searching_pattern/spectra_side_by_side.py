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
        mask =  (mz_min <= experimental_mz) & (experimental_mz < mz_max)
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
        'tolerance': tolerance
    }

    return data

xmin, xhi = (408, 450)
xmin2, xhi2 = (389, 408)
scale_factor = 30.0

HgClBrI_data = load_data("NTP_data_processed_HgClBrI_search_for_HgClI.xlsx", (xmin, xhi))
HgClNO3I_data = load_data("NTP_data_processed_HgClNO3I_search_for_HgClI.xlsx", (xmin, xhi))
HgCl2I_data = load_data("NTP_data_processed_HgCl2I _search_for_HgClI.xlsx", (xmin2, xhi2))

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.vlines(HgClBrI_data['theoretical_mz'] + HgClBrI_data['shift'], [0], scale_factor * HgClBrI_data['theoretical_intensity'] / HgClBrI_data['scaling_factor'], color='tab:blue')
ax.vlines(HgClNO3I_data['theoretical_mz'] + HgClNO3I_data['shift'], [0], scale_factor * HgClNO3I_data['theoretical_intensity'] / HgClNO3I_data['scaling_factor'], color='tab:blue')
ax.vlines(HgCl2I_data['theoretical_mz'] + HgCl2I_data['shift'], [0], HgCl2I_data['theoretical_intensity'] / HgCl2I_data['scaling_factor'], color='tab:blue')
ax.vlines(HgClBrI_data['experimental_mz'], [0], -scale_factor * HgClBrI_data['experimental_intensity'], color='tab:red')
ax.vlines(HgCl2I_data['experimental_mz'], [0], -HgCl2I_data['experimental_intensity'], color='tab:red')
ax.axvline(xmin, ls='-', color='k', linewidth=0.5)
# for val in HgI3_weak_data['matched_experimental_mz']:
#     ax.axvline(val, color='gold', linewidth=4, alpha=0.4)
ax.axhline(0, ls='-', color='k', linewidth=0.5)

ymin, ymax = ax.get_ylim()
ymin = min(ymin, -ymax)
ymax = max(ymax, -ymin)
ax.set_ylim((ymin * 1.7, ymax * 1.1))
ax.set_xlim((min(xmin, xmin2), max(xhi, xhi2)))
ax.set_yticks([])
ax.set_xticks([])

def make_parity_plot(data):
    figp, axp = plt.subplots(figsize=(6.4, 4.8))
    axp.set_box_aspect(1)
    axp.set_aspect('equal', adjustable='box')
    axp.plot(data['matched_theoretical_intensity'],
               (data['matched_experimental_intensity']) * data['scaling_factor'],
               'ok', markersize=17)
    axp.plot([0, 1.15], [0, 1.15], '--k', linewidth=4)
    axp.set_xlim((-0.1, 1.25))
    axp.set_ylim((-0.1, 1.25))
    axp.set_yticks([])
    axp.set_xticks([])
    for spine in ['top', 'bottom', 'left', 'right']:
        axp.spines[spine].set_linewidth(3.5)

    return figp, axp

fig2, ax2 = make_parity_plot(HgClBrI_data)
fig3, ax3 = make_parity_plot(HgCl2I_data)
fig4, ax4 = make_parity_plot(HgClNO3I_data)

fig.savefig('overlaid_spectra.pdf')
fig2.savefig('parity_plot_HgClBrI.pdf')
fig3.savefig('parity_plot_HgCl2I.pdf')
fig4.savefig('parity_plot_HgClNO3I.pdf')

plt.show()

