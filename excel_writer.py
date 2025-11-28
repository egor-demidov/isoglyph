import io
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from dataclasses import dataclass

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


def write_data_to_excel(result: SearchResult, fig: Figure):

    with pd.ExcelWriter('output.xlsx', engine='xlsxwriter') as writer:

        workbook = writer.book

        # Add formatting
        sup = workbook.add_format({"font_script": 1})  # 1 = superscript
        normal = workbook.add_format()
        number_fmt = workbook.add_format({"num_format": "0.000"})
        auto_sci = workbook.add_format({"num_format": "0.00E+00"})

        workbook.add_worksheet('Sheet1')
        worksheet = writer.sheets["Sheet1"]

        # Set width of the first column
        worksheet.set_column("A:A", 20)

        worksheet.write('A1', 'Cosine score')
        worksheet.write('B1', result.cosine_score, number_fmt)
        worksheet.write('A2', 'Matched peaks')
        worksheet.write('B2', result.match_count)
        worksheet.write('A3', 'Area ratio')
        worksheet.write('B3', result.area_ratio, number_fmt)
        worksheet.write_rich_string('A4', 'Parity plot R', sup, '2')
        worksheet.write('B4', result.parity_plot_rsq, number_fmt)
        worksheet.write('A5', 'Weighted score')
        worksheet.write('B5', result.weighted_score, number_fmt)
        worksheet.write('A6', 'Scaling factor')
        worksheet.write('B6', result.experimental_gain, auto_sci)
        worksheet.write('A7', 'Inverse scaling factor')
        worksheet.write_formula('B7', '=1/B6', auto_sci)
        worksheet.write('A8', 'Shift')
        worksheet.write('B8', result.shift, number_fmt)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        buf.seek(0)          # Rewind buffer to start
        plt.close(fig)

        worksheet.insert_image("D2", "plot.png", {"image_data": buf})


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

