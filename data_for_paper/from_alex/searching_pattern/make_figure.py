from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D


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

    return shift

def load_data(path: Path):
    summary_df = pd.read_excel(
        path,
        sheet_name=0,
        header=None,
    )

    # Extract shift from the first sheet
    shift = get_numeric_value(summary_df, 'Shift')
    weighted_score = get_numeric_value(summary_df, 'Weighted score')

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
        'weighted_score': weighted_score
    }

    return data


HgCl2I_data = load_data("NTP_data_processed_HgCl2I _search_for_HgClI.xlsx")
HgClBrI_data = load_data("NTP_data_processed_HgClBrI_search_for_HgClI.xlsx")
HgClNO3I_data = load_data("NTP_data_processed_HgClNO3I_search_for_HgClI.xlsx")

HgCl2I_conf_data = load_data("NTP_data_processed_HgCl2I_confirmation.xlsx")
HgClBrI_conf_data = load_data("NTP_data_processed_HgClBrI_confirmation.xlsx")
HgClNO3I_conf_data = load_data("NTP_data_processed_HgClNO3I_confirmation.xlsx")

fig, axs = plt.subplot_mosaic([
    ['L', 'L', 'L'],
    ['A', 'A', 'A'],
    ['B', 'B', 'B']
], figsize=(10, 9), gridspec_kw={
        "height_ratios": [1, 20, 20],  # top row twice as tall
})

# ax.set_yscale('log')

# ax.set_ylim((1000, 10000000))

scale_change_loc = 408

def plot_search_dataset(ax, HgCl2I_data, HgClBrI_data, HgClNO3I_data, labels, zoom_label, letter):

    scale_change_idx = np.argmin(np.abs(HgCl2I_data['experimental_mz'] - scale_change_loc))

    height = 2.0 * np.max(HgCl2I_data['matched_experimental_intensity']) * 1.1
    height2 = 2.0 * np.max(HgClBrI_data['matched_experimental_intensity']) * 1.1

    ax2 = ax.twinx()

    ax.vlines(HgCl2I_data['matched_experimental_mz'], [0], [height], color='gold', linewidth=4, alpha=0.4)
    ax2.vlines(HgClBrI_data['matched_experimental_mz'], [0], [height2], color='gold', linewidth=4, alpha=0.4)
    ax2.vlines(HgClNO3I_data['matched_experimental_mz'], [0], [height2], color='gold', linewidth=4, alpha=0.4)

    ax.vlines(HgCl2I_data['experimental_mz'][:scale_change_idx], [0], HgCl2I_data['experimental_intensity'][:scale_change_idx], color='red')
    ax.vlines(HgCl2I_data['theoretical_mz'] + HgCl2I_data['shift'], height - HgCl2I_data['theoretical_intensity'] * np.max(HgCl2I_data['matched_experimental_intensity']), [height], color='tab:blue')
    ax2.vlines(HgCl2I_data['experimental_mz'][scale_change_idx:], [0], HgCl2I_data['experimental_intensity'][scale_change_idx:], color='red')
    ax2.vlines(HgClBrI_data['theoretical_mz'] + HgClBrI_data['shift'], height2 - HgClBrI_data['theoretical_intensity'] * np.max(HgClBrI_data['matched_experimental_intensity']), [height2], color='tab:blue')
    ax2.vlines(HgClNO3I_data['theoretical_mz'] + HgClNO3I_data['shift'], height2 - HgClNO3I_data['theoretical_intensity'] * np.max(HgClNO3I_data['matched_experimental_intensity']), [height2], color='tab:blue')

    ax.text(
        np.mean(HgCl2I_data['matched_experimental_mz']) - 0.25*(np.max(HgCl2I_data['matched_experimental_mz']) - np.min(HgCl2I_data['matched_experimental_mz'])),
        height * 0.5,
        f'I',
        va='center',
        ha='center',
        fontsize=16,
        bbox={
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1,
            "alpha": 0.7,
            "boxstyle": "circle,pad=0.3",
        },
    )

    ax2.text(
        np.mean(HgClNO3I_data['matched_experimental_mz']) - 0.25 * (
                    np.max(HgClNO3I_data['matched_experimental_mz']) - np.min(HgClNO3I_data['matched_experimental_mz'])),
        height2 * 0.5,
        f'II',
        va='center',
        ha='center',
        fontsize=16,
        bbox={
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1,
            "alpha": 0.7,
            "boxstyle": "circle,pad=0.3",
        },
    )

    ax2.text(
        np.mean(HgClBrI_data['matched_experimental_mz']) - 0.25 * (
                np.max(HgClBrI_data['matched_experimental_mz']) - np.min(HgClBrI_data['matched_experimental_mz'])),
        height2 * 0.5,
        f'III',
        va='center',
        ha='center',
        fontsize=16,
        bbox={
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1,
            "alpha": 0.7,
            "boxstyle": "circle,pad=0.3",
        },
    )

    top_ax = ax.secondary_xaxis(
        "top",
        functions=(lambda x: x, lambda x: x),
    )

    # top_ax.tick_params(
    #     axis="x",
    #     length=0,
    #     labelrotation=45,
    # )

    top_ax.set_xticks([399, 426, 443])
    top_ax.set_xticklabels(labels)

    ax.axvline(scale_change_loc, color='k', linewidth=1)

    ymin, ymax = ax.get_ylim()
    ymin2, ymax2 = ax2.get_ylim()

    print(ymax / ymax2)

    if zoom_label:
        ax2.text(scale_change_loc + 1, height2 - 3000, f'x{(ymax / ymax2):.0f} zoom', fontsize=15, va='top')
    ax2.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
    )

    ax.text(
        0.02,
        0.95,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight='semibold',
        fontsize=16
    )

    ax.set_ylabel('Signal')
    ax2.set_ylabel('Signal')
    ax.set_xlabel('$m/z$')

plot_search_dataset(axs['A'], HgCl2I_data, HgClBrI_data, HgClNO3I_data,
                    labels=["$\\rm HgClI + 35.5\\ amu$", "$\\rm HgClI + 62.7\\ amu$", "$\\rm HgClI + 79.7\\ amu$"], zoom_label=True, letter='(a)')
plot_search_dataset(axs['B'], HgCl2I_conf_data, HgClBrI_conf_data, HgClNO3I_conf_data,
                    labels=["$\\rm HgCl_2I$", "$\\rm HgClBrI$", "$\\rm HgClNO_3I$"], zoom_label=False, letter='(b)')


# legend_handles = [
#     Line2D(
#         [0], [0],
#         color="red",
#         linewidth=2,
#         label="Experimental spectrum",
#     ),
#     Line2D(
#         [0], [0],
#         color="tab:blue",
#         linewidth=2,
#         label="Theoretical spectrum",
#     ),
#     Line2D(
#         [0], [0],
#         color="gold",
#         linewidth=6,
#         alpha=0.4,
#         label="Matched peaks",
#     ),
# ]

legend_handles = [
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=2, color="red",
           label="Experimental spectrum"),
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=2, color="tab:blue",
           label="Theoretical spectrum"),
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=6, color="gold", alpha=0.4,
           label="Matched peaks"),
]

axs["L"].axis("off")

axs["L"].legend(
    handles=legend_handles,
    loc="center",
    ncol=3,
    frameon=False,
    handlelength=2.5,
    columnspacing=2.5,
    bbox_to_anchor=(0.5, -1.6),
)

# for sm_ax, data, data_search in zip(
#         (axs['B'], axs['C'], axs['D']),
#         (HgCl2I_conf_data, HgClBrI_conf_data, HgClNO3I_conf_data),
#         (HgCl2I_data, HgClBrI_data, HgClNO3I_data)
# ):
#
#     # sm_ax.vlines(data['matched_experimental_mz'], [0], data['matched_experimental_intensity'], color='tab:red', line)
#     sm_ax.vlines(data['theoretical_mz'] + data['shift'], [0], data['theoretical_intensity'], color='tab:blue')
#     sm_ax.vlines(data_search['theoretical_mz'] + data_search['shift'], [0], data_search['theoretical_intensity'], color='tab:purple')
#     # sm_ax.vlines(data['matched_theoretical_mz'], [0], data['matched_theoretical_intensity'], color='tab:purple')
#
#     sm_ax.tick_params(
#         axis="y",
#         left=False,
#         labelleft=False,
#     )

plt.tight_layout()
plt.savefig('figure_search.png', dpi=300)
plt.savefig('figure_search.pdf')
plt.show()
