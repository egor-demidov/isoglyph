import io
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from dataclasses import dataclass
from deconvolution import Match
from deconvolution import MixedSpectrum as dc_MixedSpectrum
from gui_processing_logic import CompoundLine
from pathlib import Path
from matchms import Spectrum


@dataclass
class SearchResult:
    shift: float
    tolerance: float
    match_count: int
    cosine_score: float
    weighted_score: float
    experimental_gain: float
    experimental_background: float
    parity_plot_rsq: float
    area_ratio: float
    sn_ratio: float
    rms_mz_offset: float
    match: Match


def write_spectrum(worksheet, col1, col2, spectrum, bold, number_fmt):
    worksheet.write(f'{col1}2', 'm/z', bold)
    worksheet.write(f'{col2}2', 'intensity', bold)
    for i in range(len(spectrum.mz)):
        worksheet.write(f'{col1}{3 + i}', spectrum.mz[i], number_fmt)
        worksheet.write(f'{col2}{3 + i}', spectrum.intensities[i], number_fmt)

def write_mixed_spectrum(worksheet, col1, col2, col3, compound_a_formula,
                         spectrum1, spectrum2, bold, number_fmt):

    worksheet.write(f'{col1}2', 'm/z', bold)
    worksheet.write(f'{col2}2', 'intensity', bold)
    worksheet.write(f'{col3}2', f'frac. {compound_a_formula}', bold)
    for i in range(len(spectrum1.mz)):
        worksheet.write(f'{col1}{3 + i}', spectrum1.mz[i], number_fmt)
        worksheet.write(f'{col2}{3 + i}', spectrum1.intensities[i] + spectrum2.intensities[i], number_fmt)
        worksheet.write(f'{col3}{3 + i}', spectrum1.intensities[i] / (spectrum1.intensities[i] + spectrum2.intensities[i]), number_fmt)

# TODO: include solved mixture in excel output
def write_data_to_excel(result: SearchResult,
                        fig: Figure,
                        average_mass: float,
                        compound_lines: list[CompoundLine],
                        candidate_ranking: int,
                        candidate_count: int,
                        min_rel_intensity_theoretical: float,
                        min_abs_intensity_experimental: float,
                        peak_separation: float,
                        search_window_absolute: bool,
                        search_window_min: float,
                        search_window_max: float,
                        search_window_width: float,
                        tolerance: float,
                        estimate_background: bool,
                        spectrum_type_centroid: bool,
                        centroiding_hi_res: bool,
                        sn_ratio: float,
                        sg_poly_order: int,
                        sg_frame_length: int,
                        centroid_separation: float,
                        centroid_peak_width: float,
                        centroid_spacing_difference: float,
                        experimental_spectrum_path: Path,
                        theoretical_spectrum: Spectrum,
                        experimental_spectrum: Spectrum,
                        matched_theoretical_spectrum: Spectrum,
                        matched_experimental_spectrum: Spectrum,
                        filename: str,
                        # Mixture solver parameters
                        find_mixture_mode: bool,
                        theoretical_compound_a_spectrum: Spectrum,
                        theoretical_compound_b_spectrum: Spectrum,
                        matched_compound_a_spectrum: Spectrum,
                        matched_compound_b_spectrum: Spectrum
                    ):

    try:
        with pd.ExcelWriter(filename,
                            engine='xlsxwriter',
                            engine_kwargs={
                                "options": {
                                    "nan_inf_to_errors": True
                                }
                            }) as writer:

            workbook = writer.book

            # Add formatting
            sup = workbook.add_format({"font_script": 1})  # 1 = superscript
            normal = workbook.add_format()
            border = workbook.add_format({"border": 1})
            bold = workbook.add_format({"bold": True})
            wrap = workbook.add_format({"text_wrap": True})
            bold_center = workbook.add_format({
                "bold": True,
                "align": "center",
                "valign": "vcenter"
            })
            number_fmt = workbook.add_format({"num_format": "0.000"})
            auto_sci = workbook.add_format({"num_format": "0.00E+00"})
            percent = workbook.add_format({"num_format": "0%"})

            workbook.add_worksheet('Summary')
            workbook.add_worksheet('Spectra')
            worksheet = writer.sheets["Summary"]

            # Set width of the first column
            worksheet.set_column("A:A", 35)
            worksheet.set_column("B:B", 20)

            # Write general inputs
            general_inputs_offset = 0
            worksheet.merge_range(f'A{general_inputs_offset + 1}:B{general_inputs_offset + 1}',
                                  f'Run inputs', bold_center)
            worksheet.write(f'A{general_inputs_offset + 2}', 'Path to spectrum')
            worksheet.write(f'B{general_inputs_offset + 2}', str(experimental_spectrum_path), wrap)
            worksheet.write(f'A{general_inputs_offset + 3}', 'Peak separation, amu (theoretical)')
            worksheet.write(f'B{general_inputs_offset + 3}', peak_separation, number_fmt)
            worksheet.write(f'A{general_inputs_offset + 4}', 'Min. rel. intensity (theoretical)')
            worksheet.write(f'B{general_inputs_offset + 4}', min_rel_intensity_theoretical, number_fmt)
            worksheet.write(f'A{general_inputs_offset + 5}', 'Min. abs. intensity (experimental)')
            worksheet.write(f'B{general_inputs_offset + 5}', min_abs_intensity_experimental, number_fmt)
            worksheet.write(f'A{general_inputs_offset + 6}', 'Tolerance, amu')
            worksheet.write(f'B{general_inputs_offset + 6}', tolerance, number_fmt)
            worksheet.write(f'A{general_inputs_offset + 7}', 'Estimate background')
            worksheet.write(f'B{general_inputs_offset + 7}', 'yes' if estimate_background else 'no')
            worksheet.write(f'A{general_inputs_offset + 8}', 'Search window type')
            worksheet.write(f'B{general_inputs_offset + 8}', 'absolute bounds' if search_window_absolute else 'window width')
            if search_window_absolute:
                worksheet.write(f'A{general_inputs_offset + 9}', 'Minimum, amu')
                worksheet.write(f'B{general_inputs_offset + 9}', search_window_min, number_fmt)
                worksheet.write(f'A{general_inputs_offset + 10}', 'Maximum, amu')
                worksheet.write(f'B{general_inputs_offset + 10}', search_window_max, number_fmt)
            else:
                worksheet.write(f'A{general_inputs_offset + 9}', 'Width, amu')
                worksheet.write(f'B{general_inputs_offset + 9}', search_window_width, number_fmt)
            window_type_offset = 1 if search_window_absolute else 0
            worksheet.write(f'A{general_inputs_offset + window_type_offset + 10}', 'Spectrum type')
            worksheet.write(f'B{general_inputs_offset + window_type_offset + 10}',
                            'centroid' if spectrum_type_centroid else 'profile')
            if not spectrum_type_centroid:
                worksheet.write(f'A{general_inputs_offset + window_type_offset + 11}', 'Signal to noise ratio')
                worksheet.write(f'B{general_inputs_offset + window_type_offset + 11}', sn_ratio, number_fmt)
                worksheet.write(f'A{general_inputs_offset + window_type_offset + 12}', 'S.G. frame length')
                worksheet.write(f'B{general_inputs_offset + window_type_offset + 12}', sg_frame_length)
                worksheet.write(f'A{general_inputs_offset + window_type_offset + 13}', 'S.G. polynomial order')
                worksheet.write(f'B{general_inputs_offset + window_type_offset + 13}', sg_poly_order)
                worksheet.write(f'A{general_inputs_offset + window_type_offset + 14}', 'Centroiding algorithm')
                algorithm = 'hi-res' if centroiding_hi_res else 'iterative'
                worksheet.write(f'B{general_inputs_offset + window_type_offset + 14}', algorithm)

                if centroiding_hi_res:
                    worksheet.write(f'A{general_inputs_offset + window_type_offset + 15}', 'Peak separation, amu')
                    worksheet.write(f'B{general_inputs_offset + window_type_offset + 15}', centroid_separation, number_fmt)
                else:
                    worksheet.write(f'A{general_inputs_offset + window_type_offset + 15}', 'Peak width, amu')
                    worksheet.write(f'B{general_inputs_offset + window_type_offset + 15}', centroid_peak_width,
                                    number_fmt)
                    worksheet.write(f'A{general_inputs_offset + window_type_offset + 16}', 'Spacing difference, amu')
                    worksheet.write(f'B{general_inputs_offset + window_type_offset + 16}', centroid_spacing_difference,
                                    number_fmt)

            # Write compound lines
            compound_lines_offset = 12
            if search_window_absolute:
                compound_lines_offset += 1
            if not spectrum_type_centroid:
                if not centroiding_hi_res:
                    compound_lines_offset += 5
                else:
                    compound_lines_offset += 4
            if find_mixture_mode:
                worksheet.merge_range(f'A{compound_lines_offset + 1}:C{compound_lines_offset + 1}',
                                      f'Matched compound mixture', bold_center)
            else:
                # Write mixture solver data
                worksheet.merge_range(f'A{compound_lines_offset + 1}:C{compound_lines_offset + 1}',
                                      f'Solved compound mixture', bold_center)

            worksheet.write(f'A{compound_lines_offset + 2}', 'Compound')
            worksheet.write(f'B{compound_lines_offset + 2}', 'Fraction')
            worksheet.write(f'C{compound_lines_offset + 2}', 'Charge')
            for i in range(len(compound_lines)):
                worksheet.write(f'A{compound_lines_offset + 3 + i}', compound_lines[i].formula)
                worksheet.write(f'B{compound_lines_offset + 3 + i}', compound_lines[i].fraction, percent)
                worksheet.write(f'C{compound_lines_offset + 3 + i}', compound_lines[i].charge)

            # Write candidate statistics
            candidate_stats_offset = compound_lines_offset + 3 + len(compound_lines)
            worksheet.merge_range(f'A{candidate_stats_offset + 1}:B{candidate_stats_offset + 1}', f'Candidate {candidate_ranking}/{candidate_count} statistics', bold_center)
            worksheet.write(f'A{candidate_stats_offset+2}', 'Cosine score')
            worksheet.write(f'B{candidate_stats_offset+2}', result.cosine_score, number_fmt)
            worksheet.write(f'A{candidate_stats_offset+3}', 'Matched peaks')
            worksheet.write(f'B{candidate_stats_offset+3}', result.match_count)
            worksheet.write(f'A{candidate_stats_offset+4}', 'Area ratio')
            worksheet.write(f'B{candidate_stats_offset+4}', result.area_ratio, number_fmt)
            worksheet.write_rich_string(f'A{candidate_stats_offset+5}', 'Parity plot R', sup, '2')
            worksheet.write(f'B{candidate_stats_offset+5}', result.parity_plot_rsq, number_fmt)
            worksheet.write(f'A{candidate_stats_offset+6}', 'Weighted score')
            worksheet.write(f'B{candidate_stats_offset+6}', result.weighted_score, number_fmt)
            worksheet.write(f'A{candidate_stats_offset+7}', 'Scaling factor')
            worksheet.write(f'B{candidate_stats_offset+7}', result.experimental_gain, auto_sci)
            worksheet.write(f'A{candidate_stats_offset+8}', 'Inverse scaling factor')
            worksheet.write_formula(f'B{candidate_stats_offset+8}', '=1/B6', auto_sci)
            worksheet.write(f'A{candidate_stats_offset+9}', 'Shift')
            worksheet.write(f'B{candidate_stats_offset+9}', result.shift, number_fmt)
            worksheet.write(f'A{candidate_stats_offset + 10}', 'Estimated signal to noise ratio:')
            worksheet.write(f'B{candidate_stats_offset + 10}', result.sn_ratio, number_fmt)
            worksheet.write(f'A{candidate_stats_offset + 11}', 'R.M.S. m/z offset')
            worksheet.write(f'B{candidate_stats_offset + 11}', result.rms_mz_offset, number_fmt)
            worksheet.write(f'A{candidate_stats_offset+12}', 'Average mass, amu')
            worksheet.write(f'B{candidate_stats_offset+12}', average_mass, number_fmt)
            worksheet.write(f'A{candidate_stats_offset+13}', 'Background signal')
            if estimate_background:
                worksheet.write(f'B{candidate_stats_offset+13}', result.experimental_background, number_fmt)
            else:
                worksheet.write(f'B{candidate_stats_offset+13}', 'N/A')

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150)
            buf.seek(0)          # Rewind buffer to start
            plt.close(fig)

            worksheet.write('E1', 'Candidate plot', bold)
            worksheet.insert_image("E2", "plot.png", {"image_data": buf})

            # Write spectra to a separate worksheet
            worksheet = writer.sheets["Spectra"]

            if find_mixture_mode:
                worksheet.merge_range(f'A1:B1',
                                      f'Full experimental spectrum', bold_center)
                worksheet.merge_range(f'C1:D1',
                                      f'Full theoretical spectrum', bold_center)
                worksheet.merge_range(f'E1:F1',
                                      f'Matched theoretical spectrum', bold_center)
                worksheet.merge_range(f'G1:H1',
                                      f'Matched experimental spectrum', bold_center)
                worksheet.set_column("A:H", 20)

                # Write full experimental spectrum
                write_spectrum(worksheet, 'A', 'B', experimental_spectrum, bold, number_fmt)
                # Write full theoretical spectrum
                write_spectrum(worksheet, 'C', 'D', theoretical_spectrum, bold, number_fmt)
                # Write matched theoretical spectrum
                write_spectrum(worksheet, 'E', 'F', matched_theoretical_spectrum, bold, number_fmt)
                # Write matched experimental spectrum
                write_spectrum(worksheet, 'G', 'H', matched_experimental_spectrum, bold, number_fmt)

            else:
                worksheet.merge_range(f'A1:B1',
                                      f'Full experimental spectrum', bold_center)
                worksheet.merge_range(f'C1:E1',
                                      f'Full theoretical spectrum', bold_center)
                worksheet.merge_range(f'F1:H1',
                                      f'Matched theoretical spectrum', bold_center)
                worksheet.merge_range(f'I1:J1',
                                      f'Matched experimental spectrum', bold_center)
                worksheet.set_column("A:J", 20)

                # Write full experimental spectrum
                write_spectrum(worksheet, 'A', 'B', experimental_spectrum, bold, number_fmt)
                # Write full theoretical spectrum
                write_mixed_spectrum(worksheet, 'C', 'D', 'E', compound_lines[i].formula,
                                     theoretical_compound_a_spectrum, theoretical_compound_b_spectrum, bold, number_fmt)
                # Write matched theoretical spectrum
                write_mixed_spectrum(worksheet, 'F', 'G', 'H', compound_lines[i].formula,
                                     matched_compound_a_spectrum, matched_compound_b_spectrum, bold, number_fmt)
                # Write matched experimental spectrum
                write_spectrum(worksheet, 'I', 'J', matched_experimental_spectrum, bold, number_fmt)

    except PermissionError:
        # TODO: add handling (if the file if open, it can not be overwritten)
        return False

    return True


# Excel writer with xlsxwriter engine
# with pd.ExcelWriter("output.xlsx", engine="xlsxwriter") as writer:
#
#     # -------------------------------------------------
#     # 1. Create sample DataFrame
#     # -------------------------------------------------
#     df = pd.DataFrame({
#         "x": [1, 2, 3, 4, 5],
#         "y": [2, 4, 1, 3, 7]
#     })
#
#     df.to_excel(writer, sheet_name="Sheet1", index=False)
#
#     # -------------------------------------------------
#     # 2. Create Matplotlib figure in memory
#     # -------------------------------------------------
#     fig, ax = plt.subplots()
#     ax.plot(df["x"], df["y"])
#     ax.set_title("Example Plot")
#
#     buf = io.BytesIO()
#     fig.savefig(buf, format="png", dpi=150)
#     buf.seek(0)          # Rewind buffer to start
#     plt.close(fig)
#
#     # -------------------------------------------------
#     # 3. Insert image into Excel directly from memory
#     # -------------------------------------------------
#     workbook  = writer.book
#     worksheet = writer.sheets["Sheet1"]
#
#     worksheet.insert_image("D2", "plot.png", {"image_data": buf})

