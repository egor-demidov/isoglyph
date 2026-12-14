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

def get_string(summary_df, name):
    shift_rows = summary_df.index[
        summary_df.iloc[:, 0].astype(str).str.strip().eq(name)
    ]

    if len(shift_rows) == 0:
        raise ValueError(f"No '{name}' row found in the first sheet")

    return summary_df.iloc[shift_rows[0], 1]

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
    spectrum_path = get_string(summary_df, 'Path to spectrum')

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
        'tolerance': tolerance,
        'spectrum_path': spectrum_path
    }

    return data

xmin, xhi = (481, 495)

HgBr2I_data = load_data("matched_HgBr2I.xlsx", (xmin, xhi))
HgClI2_data = load_data("matched_HgClI2.xlsx", (xmin, xhi))
profile_spec = np.loadtxt(HgClI2_data['spectrum_path'], skiprows=0, delimiter='\t')

fig, ax = plt.subplots(figsize=(6.4, 6.0))
ax.vlines(HgBr2I_data['theoretical_mz'] + HgBr2I_data['shift'], [0], HgBr2I_data['theoretical_intensity'] / HgBr2I_data['scaling_factor'], color='tab:blue')
ax.vlines(HgClI2_data['theoretical_mz'] + HgClI2_data['shift'], [0], HgClI2_data['theoretical_intensity'] / HgClI2_data['scaling_factor'], color='tab:purple')
ax.vlines(HgBr2I_data['experimental_mz'], [0], -HgBr2I_data['experimental_intensity'], color='tab:red')
# ax.plot(profile_spec[profile_spec_mask, 0], -profile_spec[profile_spec_mask, 1], color='k')
# for val in HgI3_weak_data['matched_experimental_mz']:
#     ax.axvline(val, color='gold', linewidth=4, alpha=0.4)
ax.axhline(0, ls='-', color='k', linewidth=0.5)

ymin, ymax = ax.get_ylim()
ymin = min(ymin, -ymax)
ymax = max(ymax, -ymin)
ax.set_ylim((ymin * 2.5, ymax * 1.1))
ax.set_yticks([])
ax.set_xticks([])

def add_inset(xlim, ylim, pos):
    # [left, bottom, width, height], as fractions of the main axes
    axins = ax.inset_axes(pos)
    axins.plot(profile_spec[:, 0], -profile_spec[:, 1], color='k', linewidth=0.8)
    axins.vlines(HgBr2I_data['theoretical_mz'] + HgBr2I_data['shift'], [0],
              HgBr2I_data['theoretical_intensity'] / HgBr2I_data['scaling_factor'], color='tab:blue')
    axins.vlines(HgClI2_data['theoretical_mz'] + HgClI2_data['shift'], [0],
              HgClI2_data['theoretical_intensity'] / HgClI2_data['scaling_factor'], color='tab:purple')
    axins.vlines(HgBr2I_data['experimental_mz'], [0], -HgBr2I_data['experimental_intensity'], color='tab:red')
    axins.axhline(0, ls='-', color='k', linewidth=0.5)
    axins.xaxis.set_zorder(10)

    # Zoom region
    axins.set_xlim(xlim)
    axins.set_ylim(ylim)

    axins.set_yticks([])

    experimental_mz = np.asarray(HgBr2I_data['experimental_mz'])
    ticks = np.unique(experimental_mz[
                          (experimental_mz >= min(xlim))
                          & (experimental_mz <= max(xlim))
                          ])

    if ticks.size > 2:
        ticks = ticks[[0, 1]]

    axins.set_xticks(ticks)
    axins.set_xticklabels(
        [f'{mz:.2f}' for mz in ticks],
        rotation=90,
        ha='center',
        va='top',
        fontsize=8,
    )
    axins.tick_params(axis='x', direction='in', pad=-10)

    for label in axins.get_xticklabels():
        label.set_verticalalignment('bottom')
        label.set_path_effects([
            pe.withStroke(linewidth=3, foreground='white'),
        ])

    # Outline the zoomed region and connect it to the inset
    # ax.indicate_inset_zoom(axins, edgecolor="gray")

margin = 0.04
width = 0.12
add_inset((486.69, 486.76), (-2e5, 2e5), [margin, 0.05, width, 0.35])
add_inset((487.69, 487.76), (-4e5, 4e5), [2*margin + width, 0.05, width, 0.35])
add_inset((488.69, 488.76), (-4e5, 4e5), [3*margin + 2*width, 0.05, width, 0.35])
add_inset((489.69, 489.76), (-4e5, 4e5), [4*margin + 3*width, 0.05, width, 0.35])
add_inset((490.69, 490.76), (-4e5, 4e5), [5*margin + 4*width, 0.05, width, 0.35])
add_inset((492.69, 492.76), (-4e5, 4e5), [6*margin + 5*width, 0.05, width, 0.35])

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

fig2, ax2 = make_parity_plot(HgBr2I_data)
fig3, ax3 = make_parity_plot(HgClI2_data)

fig.savefig('overlaid_spectra.pdf')
fig2.savefig('parity_plot_HgBr2I.pdf')
fig3.savefig('parity_plot_HgClI2.pdf')

plt.show()

