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

def get_compound_A(summary_df):
    shift_rows = summary_df.index[
        summary_df.iloc[:, 0].astype(str).str.strip().eq('Compound')
    ]

    if len(shift_rows) == 0:
        raise ValueError(f"No Compound row found in the first sheet")

    return summary_df.iloc[shift_rows[0]+1, 0]

def load_data(path: Path, mz_range=None, shift_data=0):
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
    compound_name = get_compound_A(summary_df)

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


    def read_mixed_spectrum(df: pd.DataFrame, name: str, compound_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        frac_key = f'frac. {compound_name}'

        """Extract one spectrum and remove rows with missing values."""
        spectrum = (
            df[name][["m/z", "intensity", frac_key]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )

        mz = spectrum["m/z"].to_numpy(dtype=float)
        intensity = spectrum["intensity"].to_numpy(dtype=float)
        frac = spectrum[frac_key].to_numpy(dtype=float)

        return mz, intensity, frac


    experimental_mz, experimental_intensity = read_spectrum(
        df, "Full experimental spectrum"
    )

    theoretical_mz, theoretical_intensity, theoretical_frac = read_mixed_spectrum(
        df, "Full theoretical spectrum", compound_name
    )

    matched_theoretical_mz, matched_theoretical_intensity, matched_theoretical_frac = read_mixed_spectrum(
        df, "Matched theoretical spectrum", compound_name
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
        'experimental_mz': experimental_mz+shift_data,
        'experimental_intensity': experimental_intensity,
        'theoretical_mz': theoretical_mz+shift_data,
        'theoretical_intensity': theoretical_intensity,
        'theoretical_frac': theoretical_frac,
        'matched_theoretical_mz': matched_theoretical_mz+shift_data,
        'matched_theoretical_intensity': matched_theoretical_intensity,
        'matched_theoretical_frac': matched_theoretical_frac,
        'matched_experimental_mz': matched_experimental_mz+shift_data,
        'matched_experimental_intensity': matched_experimental_intensity,
        'shift': shift,
        'weighted_score': weighted_score,
        'scaling_factor': scaling_factor,
        'background': background
    }

    return data

xmin, xhi = (385, 409)
xmin2, xhi2 = (429, 454)
xmin3, xhi3 = (476, 500)
vmargin = 10

HgClBr2_HgCl2I_1_218 = load_data("1.218/HgClBr2_HgCl2I_processed.xlsx", (xmin, xhi))
HgBr3_HgClBrI_1_218 = load_data("1.218/HgBr3_HgClBrI_processed.xlsx", (xmin2, xhi2), xhi-xmin2)
HgBr2I_HgClI2_1_218 = load_data("1.218/HgBr2I_HgClI2_processed.xlsx", (xmin3, xhi3), xhi2-xmin3 + xhi-xmin2)

max_matched_exp_peak = np.max(
    np.concatenate([
        HgBr3_HgClBrI_1_218['matched_experimental_intensity'],
        HgClBr2_HgCl2I_1_218['matched_experimental_intensity'],
        HgBr2I_HgClI2_1_218['matched_experimental_intensity']
    ])
)

fig, ax = plt.subplots(figsize=(6.4, 4.0))

def plot_pair(data):
    comp_a_top = data['theoretical_intensity'] * data['theoretical_frac'] / data['scaling_factor']
    comp_b_bottom = comp_a_top + vmargin
    comp_b_top = comp_b_bottom + data['theoretical_intensity'] * (1.0 - data['theoretical_frac']) / data['scaling_factor']

    ax.vlines(data['theoretical_mz'] + data['shift'], [0], comp_a_top, color='tab:blue')
    ax.vlines(data['theoretical_mz'] + data['shift'], comp_b_bottom, comp_b_top, color='tab:purple')
    ax.vlines(data['experimental_mz'], [0], -np.clip(data['experimental_intensity'], None, max_matched_exp_peak*1.2), color='tab:red', alpha=0.2, linewidth=1.5)
    ax.vlines(data['matched_experimental_mz'], [0], -data['matched_experimental_intensity'], color='tab:red')

plot_pair(HgClBr2_HgCl2I_1_218)
plot_pair(HgBr3_HgClBrI_1_218)
plot_pair(HgBr2I_HgClI2_1_218)
# ax.axvline(xhi, ls='-', color='k', linewidth=0.5)
# ax.axvline(xhi2 + xhi-xmin2, ls='-', color='k', linewidth=0.5)
# for val in HgI3_weak_data['matched_experimental_mz']:
#     ax.axvline(val, color='gold', linewidth=4, alpha=0.4)
ax.axhline(0, ls='-', color='k', linewidth=0.5)

ymin, ymax = ax.get_ylim()
ymin = min(ymin, -ymax)
ymax = max(ymax, -ymin)
ax.set_ylim((ymin * 1.7, ymax * 1.0))
ax.set_xlim((xmin, xhi3 + xhi2-xmin3 + xhi-xmin2))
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

fig2, ax2 = make_parity_plot(HgClBr2_HgCl2I_1_218)
fig3, ax3 = make_parity_plot(HgBr3_HgClBrI_1_218)
fig4, ax4 = make_parity_plot(HgBr2I_HgClI2_1_218)

fig.savefig('overlaid_spectra.pdf')
fig2.savefig('parity_plot_HgClBr2_HgCl2I.pdf')
fig3.savefig('parity_plot_HgBr3_HgClBrI.pdf')
fig4.savefig('parity_plot_HgBr2I_HgClI2.pdf')

plt.show()

