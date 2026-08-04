from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.size": 12,        # default text size
})


def load_data(path: Path):

    # Extract shift from the first sheet
    summary_df = pd.read_excel(
        path,
        sheet_name=0,
        header=None,
    )

    shift_rows = summary_df.index[
        summary_df.iloc[:, 0].astype(str).str.strip().eq("Shift")
    ]

    if len(shift_rows) == 0:
        raise ValueError(f"No 'Shift' row found in the first sheet of {path}")

    shift = pd.to_numeric(
        summary_df.iloc[shift_rows[0], 1],
        errors="raise",
    )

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
        'shift': shift
    }

    return data


HgCl2I_data = load_data("NTP_data_processed_HgCl2I _search_for_HgClI.xlsx")
HgClBrI_data = load_data("NTP_data_processed_HgClBrI_search_for_HgClI.xlsx")
HgClNO3I_data = load_data("NTP_data_processed_HgClNO3I_search_for_HgClI.xlsx")

HgCl2I_conf_data = load_data("NTP_data_processed_HgCl2I_confirmation.xlsx")
HgClBrI_conf_data = load_data("NTP_data_processed_HgClBrI_confirmation.xlsx")
HgClNO3I_conf_data = load_data("NTP_data_processed_HgClNO3I_confirmation.xlsx")

fig, axs = plt.subplot_mosaic([
    ['A', 'A', 'A'],
    ['B', 'C', 'D']
], figsize=(10, 6), gridspec_kw={
        "height_ratios": [3, 2],  # top row twice as tall
})

# ax.set_yscale('log')

# ax.set_ylim((1000, 10000000))

scale_change_loc = 408
scale_change_idx = np.argmin(np.abs(HgCl2I_data['experimental_mz'] - scale_change_loc))

height = 2.0 * np.max(HgCl2I_data['matched_experimental_intensity']) * 1.1
height2 = 2.0 * np.max(HgClBrI_data['matched_experimental_intensity']) * 1.1

ax = axs['A']

ax2 = ax.twinx()

ax.vlines(HgCl2I_data['matched_experimental_mz'], [0], [height], color='gold', linewidth=4, alpha=0.4)
ax2.vlines(HgClBrI_data['matched_experimental_mz'], [0], [height2], color='gold', linewidth=4, alpha=0.4)
ax2.vlines(HgClNO3I_data['matched_experimental_mz'], [0], [height2], color='gold', linewidth=4, alpha=0.4)

ax.vlines(HgCl2I_data['experimental_mz'][:scale_change_idx], [0], HgCl2I_data['experimental_intensity'][:scale_change_idx], color='red')
ax.vlines(HgCl2I_data['theoretical_mz'] + HgCl2I_data['shift'], height - HgCl2I_data['theoretical_intensity'] * np.max(HgCl2I_data['matched_experimental_intensity']), [height], color='tab:blue')
ax2.vlines(HgCl2I_data['experimental_mz'][scale_change_idx:], [0], HgCl2I_data['experimental_intensity'][scale_change_idx:], color='red')
ax2.vlines(HgClBrI_data['theoretical_mz'] + HgClBrI_data['shift'], height2 - HgClBrI_data['theoretical_intensity'] * np.max(HgClBrI_data['matched_experimental_intensity']), [height2], color='tab:blue')
ax2.vlines(HgClNO3I_data['theoretical_mz'] + HgClNO3I_data['shift'], height2 - HgClNO3I_data['theoretical_intensity'] * np.max(HgClNO3I_data['matched_experimental_intensity']), [height2], color='tab:blue')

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
top_ax.set_xticklabels(["$\\rm HgClI + 35.5\\ amu$", "$\\rm HgClI + 62.7\\ amu$", "$\\rm HgClI + 79.7\\ amu$"])

ax.axvline(scale_change_loc, color='k', linewidth=1)

ymin, ymax = ax.get_ylim()
ymin2, ymax2 = ax2.get_ylim()

print(ymax / ymax2)

ax2.text(scale_change_loc + 1, height2 - 3000, f'x{(ymax / ymax2):.0f} zoom', fontsize=15, va='top')
ax2.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0),
)

for sm_ax, data, data_search in zip(
        (axs['B'], axs['C'], axs['D']),
        (HgCl2I_conf_data, HgClBrI_conf_data, HgClNO3I_conf_data),
        (HgCl2I_data, HgClBrI_data, HgClNO3I_data)
):

    # sm_ax.vlines(data['matched_experimental_mz'], [0], data['matched_experimental_intensity'], color='tab:red', line)
    sm_ax.vlines(data['theoretical_mz'] + data['shift'], [0], data['theoretical_intensity'], color='tab:blue')
    sm_ax.vlines(data_search['theoretical_mz'] + data_search['shift'], [0], data_search['theoretical_intensity'], color='tab:purple')
    # sm_ax.vlines(data['matched_theoretical_mz'], [0], data['matched_theoretical_intensity'], color='tab:purple')

    sm_ax.tick_params(
        axis="y",
        left=False,
        labelleft=False,
    )

plt.tight_layout()
plt.show()
