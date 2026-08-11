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

def load_data(path: Path):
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

    data = {
        'experimental_mz': experimental_mz,
        'experimental_intensity': experimental_intensity,
        'theoretical_mz': theoretical_mz,
        'theoretical_intensity': theoretical_intensity,
        'theoretical_frac': theoretical_frac,
        'matched_theoretical_mz': matched_theoretical_mz,
        'matched_theoretical_intensity': matched_theoretical_intensity,
        'matched_theoretical_frac': matched_theoretical_frac,
        'matched_experimental_mz': matched_experimental_mz,
        'matched_experimental_intensity': matched_experimental_intensity,
        'shift': shift,
        'weighted_score': weighted_score,
        'scaling_factor': scaling_factor,
        'background': background
    }

    return data


HgClBr2_HgCl2I_1_218 = load_data("5.740/HgClBr2_HgCl2I_processed.xlsx")
HgBr3_HgClBrI_1_218 =  load_data("5.740/HgBr3_HgClBrI_processed.xlsx")
HgBr2I_HgClI2_1_218 =  load_data("5.740/HgBr2I_HgClI2_processed.xlsx")

fig1, axs1 = plt.subplot_mosaic([
    ['L', 'L', 'L'],
    ['A', 'A', 'A'],
    ['B', 'C', 'D'],
], figsize=(10, 8), gridspec_kw={
        "height_ratios": [1, 20, 10],  # top row twice as tall
})

# ax.set_yscale('log')

# ax.set_ylim((1000, 10000000))


def plot_search_dataset(ax, inset_ax, data, label_locs, labels, b_label_locs, b_labels, letter, sigal_ceiling=None, xlim=None, number_matches=False, parity_plot_inset=True,
                        extra_data_scale_orig=None, extra_inset_axs=None, extra_data_scale_zoomed=None, scale_change_loc=None, signal_sc_ceiling=None, second_ax_side='left', mz_margin=0.0,
                        parity_plot_inset_sc=True, label_locs_sc=None, labels_sc=None, inset_sc_pos=[[0.1, 0.4, 0.5, 0.5]]):

    height = 2.0 * np.max(data['matched_experimental_intensity']) * 1.1
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    if scale_change_loc is not None:
        scale_change_idx = np.argmin(np.abs(data['experimental_mz'] - scale_change_loc))

        margin_end_idx = np.argmin(np.abs(data['experimental_mz'] - (scale_change_loc - mz_margin)))

        exp_mz = data['experimental_mz'][scale_change_idx:]
        exp_int = data['experimental_intensity'][scale_change_idx:]
        exp_mz_sc_orig = data['experimental_mz'][:margin_end_idx]
        exp_mz_sc = exp_mz_sc_orig + mz_margin
        exp_int_sc = data['experimental_intensity'][:margin_end_idx]
    else:
        exp_mz = data['experimental_mz']
        exp_int = data['experimental_intensity']

    if sigal_ceiling is not None:
        exp_int = np.clip(exp_int, a_min=None, a_max=sigal_ceiling)

    if signal_sc_ceiling is not None:
        exp_int_sc = np.clip(exp_int_sc, a_min=None, a_max=signal_sc_ceiling)

    ax.vlines(data['matched_experimental_mz'], [0], [height], color='gold', linewidth=4, alpha=0.4)

    margin = 0.03 * np.max(data['theoretical_intensity']) * np.max(data['matched_experimental_intensity'])
    comp_a_baseline = height - data['theoretical_frac'] * data['theoretical_intensity'] * np.max(data['matched_experimental_intensity'])
    comp_b_baseline = comp_a_baseline - (1.0 - data['theoretical_frac']) * data['theoretical_intensity'] * np.max(data['matched_experimental_intensity'])

    ax.vlines(exp_mz, [0], exp_int, color='red', alpha=0.2)
    ax.vlines(data['matched_experimental_mz'], [0], data['matched_experimental_intensity'], color='red')
    ax.vlines(data['theoretical_mz'] + data['shift'], comp_a_baseline, [height], color='tab:blue')
    ax.vlines(data['theoretical_mz'] + data['shift'], comp_a_baseline - margin, comp_a_baseline,
              color='white')
    ax.vlines(data['theoretical_mz'] + data['shift'], comp_b_baseline - margin, comp_a_baseline - margin, color='purple')

    if extra_data_scale_orig is not None:
        for i, extra_data in enumerate(extra_data_scale_orig):
            extra_height = height
            ax.vlines(extra_data['matched_experimental_mz'], [0], [extra_height], color='gold', linewidth=4, alpha=0.4)

            ax.vlines(extra_data['matched_experimental_mz'], [0], extra_data['matched_experimental_intensity'], color='red')
            margin = 0.03 * np.max(extra_data['theoretical_intensity']) * np.max(extra_data['matched_experimental_intensity'])
            comp_a_baseline = height - extra_data['theoretical_frac'] * extra_data['theoretical_intensity'] * np.max(
                extra_data['matched_experimental_intensity'])
            comp_b_baseline = comp_a_baseline - (1.0 - extra_data['theoretical_frac']) * extra_data[
                'theoretical_intensity'] * np.max(extra_data['matched_experimental_intensity'])

            # ax.vlines(exp_mz, [0], exp_int, color='red')
            ax.vlines(extra_data['theoretical_mz'] + extra_data['shift'], comp_a_baseline, [height], color='tab:blue')
            ax.vlines(extra_data['theoretical_mz'] + extra_data['shift'], comp_a_baseline - margin, comp_a_baseline,
                      color='white')
            ax.vlines(extra_data['theoretical_mz'] + extra_data['shift'], comp_b_baseline - margin, comp_a_baseline - margin,
                      color='purple')

            if extra_inset_axs:
                axins2 = extra_inset_axs[i]
                axins2.set_box_aspect(1)
                axins2.set_xticks([])
                axins2.set_yticks([])
                axins2.set_aspect('equal', adjustable='box')
                axins2.plot(extra_data['matched_theoretical_intensity'],
                           (extra_data['matched_experimental_intensity'] - extra_data['background']) * extra_data['scaling_factor'],
                           'ok')
                axins2.plot([0, 1.15], [0, 1.15], '--k')
                axins2.set_xlim((-0.1, 1.25))
                axins2.set_ylim((-0.1, 1.25))
                axins2.set_xlabel('Theoretical')
                axins2.set_ylabel('Experimental')
                axins2.patch.set_edgecolor('white')
                axins2.patch.set_linewidth(5)

                outline = [
                    pe.Stroke(linewidth=3, foreground='white'),
                    pe.Normal()
                ]

                axins2.xaxis.label.set_path_effects(outline)
                axins2.yaxis.label.set_path_effects(outline)

    if extra_data_scale_zoomed is not None:
        ax2 = ax.twinx()
        ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        extra_height = 2.0 * np.max(np.concat([extra_data['matched_experimental_intensity'] for extra_data in extra_data_scale_zoomed])) * 1.1
        ax2.vlines(exp_mz_sc, [0], exp_int_sc, color='red')

        for i, extra_data in enumerate(extra_data_scale_zoomed):

            if second_ax_side == 'left':
                # Put primary axis on the RIGHT
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")

                # Put twinx axis on the LEFT
                ax2.yaxis.tick_left()
                ax2.yaxis.set_label_position("left")

            ax2.vlines(extra_data['matched_experimental_mz'] + mz_margin, [0], [extra_height], color='gold',
                       linewidth=4,
                       alpha=0.4)
            ax2.vlines(extra_data['theoretical_mz'] + extra_data['shift'] + mz_margin,
                      extra_height - extra_data['theoretical_intensity'] * np.max(extra_data['matched_experimental_intensity']), [extra_height],
                      color='tab:blue')

            top_ax2 = ax2.secondary_xaxis(
                "top",
                functions=(lambda x: x, lambda x: x),
            )

            # top_ax.tick_params(
            #     axis="x",
            #     length=0,
            #     labelrotation=45,
            # )

            top_ax2.set_xticks(np.array(label_locs_sc)+mz_margin)
            top_ax2.set_xticklabels(labels_sc)

            if extra_inset_axs:
                axins2 = extra_inset_axs[i]
                axins2.set_box_aspect(1)
                axins2.set_xticks([])
                axins2.set_yticks([])
                axins2.set_aspect('equal', adjustable='box')
                axins2.plot(extra_data['matched_theoretical_intensity'],
                           (extra_data['matched_experimental_intensity'] - extra_data['background']) * extra_data['scaling_factor'],
                           'ok')
                axins2.plot([0, 1.15], [0, 1.15], '--k')
                axins2.set_xlim((-0.1, 1.25))
                axins2.set_ylim((-0.1, 1.25))
                axins2.set_xlabel('Theoretical')
                axins2.set_ylabel('Experimental')
                axins2.patch.set_edgecolor('white')
                axins2.patch.set_linewidth(5)

                outline = [
                    pe.Stroke(linewidth=3, foreground='white'),
                    pe.Normal()
                ]

                axins2.xaxis.label.set_path_effects(outline)
                axins2.yaxis.label.set_path_effects(outline)

    if parity_plot_inset:
        inset_ax.set_box_aspect(1)
        inset_ax.set_xticks([])
        inset_ax.set_yticks([])
        inset_ax.set_aspect('equal', adjustable='box')
        inset_ax.plot(data['matched_theoretical_intensity'],
                   (data['matched_experimental_intensity'] - data['background']) * data['scaling_factor'],
                   'ok')
        inset_ax.plot([0, 1.15], [0, 1.15], '--k')
        inset_ax.set_xlim((-0.1, 1.25))
        inset_ax.set_ylim((-0.1, 1.25))
        inset_ax.set_xlabel('Theoretical')
        inset_ax.set_ylabel('Experimental')


    if number_matches:
        ax.text(
            np.mean(data['matched_experimental_mz']) - 0.25*(np.max(data['matched_experimental_mz']) - np.min(data['matched_experimental_mz'])),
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

    top_ax = ax.secondary_xaxis(
        "top",
        functions=(lambda x: x, lambda x: x),
    )

    # top_ax.tick_params(
    #     axis="x",
    #     length=0,
    #     labelrotation=45,
    # )

    blue_tick_mask = np.ones(len(label_locs), dtype=np.bool)
    purple_tick_mask = np.zeros(len(b_label_locs), dtype=np.bool)
    blue_tick_mask = np.concat((blue_tick_mask, purple_tick_mask))

    top_ax.set_xticks(label_locs + b_label_locs)
    top_ax.set_xticklabels(labels + b_labels)

    ticks = top_ax.xaxis.get_major_ticks()
    for i, tick in enumerate(ticks):
        if blue_tick_mask[i]:
            tick.tick1line.set_color('tab:blue')  # bottom tick mark
            tick.tick2line.set_color('tab:blue')  # top tick mark, if enabled
            tick.label1.set_color('tab:blue')  # bottom tick label
            tick.label2.set_color('tab:blue')  # top tick label, if enabled
        else:
            tick.tick1line.set_color('purple')  # bottom tick mark
            tick.tick2line.set_color('purple')  # top tick mark, if enabled
            tick.label1.set_color('purple')  # bottom tick label
            tick.label2.set_color('purple')  # top tick label, if enabled

    ymin, ymax = ax.get_ylim()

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
    ax.set_xlabel('$m/z$')

    if xlim is not None:
        xlo, xhi = xlim
        xlim = (xlo+mz_margin, xhi)
        ax.set_xlim(xlim)

    if scale_change_loc is not None:
        tick_labels = np.array([tick.get_text() if value > scale_change_loc else f'{(value - mz_margin):.0f}' for tick, value in
                       zip(ax.get_xticklabels(), ax.get_xticks())])
        # print(ax.get_xticks())
        # truncated_ticks = ax.get_xticks() >= xlim[0]+mz_margin
        ax.set_xticks(ax.get_xticks()[1:-1])
        ax.set_xticklabels(tick_labels[1:-1])

        ax.axvline(scale_change_loc, color='k', linewidth=1)

        ax2.set_ylabel('Signal')

plot_search_dataset(axs1['A'], axs1['C'], HgBr2I_HgClI2_1_218,
                    label_locs=[436, 391, 483],
                    labels=["$\\rm HgBr_3$", "$\\rm HgClBr_2$", "$\\rm HgBr_2I$"],
                    b_label_locs=[445, 401, 492],
                    b_labels=["$\\rm HgClBrI$", "$\\rm HgCl_2I$", "$\\rm HgClI_2$"], letter='(a)', sigal_ceiling=1e4,
                    xlim=(380, 500), extra_data_scale_orig=[HgClBr2_HgCl2I_1_218, HgBr3_HgClBrI_1_218],
                    extra_inset_axs=[axs1['B'], axs1['D']])


legend_handles = [
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=2, color="red",
           label="Experimental spectrum"),
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=2, color="tab:blue",
           label="Theoretical spectrum A"),
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=2, color="purple",
           label="Theoretical spectrum B"),
    Line2D([0], [0], marker="|", linestyle="none",
           markersize=18, markeredgewidth=6, color="gold", alpha=0.4,
           label="Matched peaks"),
]

def apply_legend(ax):

    ax.axis("off")

    ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=2,
        frameon=False,
        handlelength=2.5,
        columnspacing=2.5,
        bbox_to_anchor=(0.5, -1.6),
    )

apply_legend(axs1['L'])

fig1.tight_layout()


fig1.savefig('figure_2.png', dpi=300)
# fig2.savefig('figure_profile.png', dpi=300)
# plt.savefig('figure_search.png', dpi=300)
# plt.savefig('figure_search.pdf')
plt.show()
