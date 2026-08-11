import numpy as np
import matplotlib.pyplot as plt
from gui_processing_logic import get_theoretical_spectrum


plt.rcParams.update({
    "font.size": 14,        # default text size
})

def get_element(element, insets=[]):
    spectrum = get_theoretical_spectrum(element, 1.0, min_peak_separation=0.0)

    mz = spectrum.mz
    intensities = spectrum.intensities

    intensities = intensities / np.sum(intensities)

    fig, ax = plt.subplots()
    ax.vlines(np.dot(mz, intensities), [0], np.sum(intensities), linewidth=3)

    fig2, ax2 = plt.subplots()
    ax2.vlines(mz, [0], intensities, linewidth=3)

    if mz[-1] - mz[0] < 3:
        ax2.set_xlim((mz[0]-1, mz[-1]+1))

    ax.set_xlim(ax2.get_xlim())
    ax2.set_ylim(ax.get_ylim())

    def apply_common_format(axis):
        axis.set_xlabel('m/z')

    apply_common_format(ax)
    apply_common_format(ax2)

    fig.tight_layout()
    fig2.tight_layout()

    print(f'Element: {element} length: {len(mz)}')
    print(mz)

    for inset, xlim, scale in insets:
        axins = ax2.inset_axes(inset)
        mask = (mz >= xlim[0]) & (mz <= xlim[1])
        print(mz[mask])
        axins.vlines(mz[mask], [0], intensities[mask], linewidth=3)
        axins.set_xlim(xlim)
        # axins.set_ylim(np.array(axins.get_ylim()) / scale)
        axins.set_xticks([])
        axins.set_yticks([])
        ax2.indicate_inset_zoom(axins, edgecolor='black')

    fig.savefig(f'average_{element}.png', dpi=300)
    fig2.savefig(f'resolved_{element}.png', dpi=300)

get_element('Hg')
get_element('Cl')
get_element('HgCl', insets=[
    ([0.05, 0.4, 0.1, 0.5], [232.930, 232.938], 2),
    ([0.3, 0.4, 0.1, 0.5], [234.931, 234.938], 2),
    ([0.5, 0.4, 0.1, 0.5], [235.933, 235.940], 2),
    ([0.7, 0.4, 0.1, 0.5], [236.933, 236.940], 2),
    ([0.85, 0.4, 0.1, 0.5], [238.935, 238.943], 2)
])

plt.show()
