import io
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from dataclasses import dataclass
from gui_processing_logic import CompoundLine


@dataclass
class SearchResult:
    shift: float
    tolerance: float
    match_count: int
    cosine_score: float
    weighted_score: float
    experimental_gain: float
    parity_plot_rsq: float
    area_ratio: float


def write_data_to_excel(result: SearchResult,
                        fig: Figure,
                        average_mass: float,
                        compound_lines: list[CompoundLine],
                        candidate_ranking: int,
                        candidate_count: int
                    ):

    with pd.ExcelWriter('output.xlsx', engine='xlsxwriter') as writer:

        workbook = writer.book

        # Add formatting
        sup = workbook.add_format({"font_script": 1})  # 1 = superscript
        normal = workbook.add_format()
        bold = workbook.add_format({"bold": True})
        bold_center = workbook.add_format({
            "bold": True,
            "align": "center",
            "valign": "vcenter"
        })
        number_fmt = workbook.add_format({"num_format": "0.000"})
        auto_sci = workbook.add_format({"num_format": "0.00E+00"})
        percent = workbook.add_format({"num_format": "0%"})

        workbook.add_worksheet('Sheet1')
        worksheet = writer.sheets["Sheet1"]

        # Set width of the first column
        worksheet.set_column("A:A", 20)

        # Write compound lines
        compound_lines_offset = 0
        worksheet.merge_range(f'A{compound_lines_offset + 1}:C{compound_lines_offset + 1}',
                              f'Matched compound mixture', bold_center)
        worksheet.write(f'A{compound_lines_offset + 2}', 'Compound')
        worksheet.write(f'B{compound_lines_offset + 2}', 'Fraction')
        worksheet.write(f'C{compound_lines_offset + 2}', 'Charge')
        for i in range(len(compound_lines)):
            worksheet.write(f'A{compound_lines_offset + 3 + i}', compound_lines[i].formula)
            worksheet.write(f'B{compound_lines_offset + 3 + i}', compound_lines[i].fraction, percent)
            worksheet.write(f'C{compound_lines_offset + 3 + i}', compound_lines[i].charge)

        # Write candidate statistics
        candidate_stats_offset = 3 + len(compound_lines)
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
        worksheet.write(f'A{candidate_stats_offset+10}', 'Average mass, amu')
        worksheet.write(f'B{candidate_stats_offset+10}', average_mass, number_fmt)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        buf.seek(0)          # Rewind buffer to start
        plt.close(fig)

        worksheet.write('E1', 'Candidate plot', bold)
        worksheet.insert_image("E2", "plot.png", {"image_data": buf})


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

