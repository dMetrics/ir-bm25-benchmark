from typing import Dict, List, Tuple

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


def prepare_annotations_workbook(
    results: List[Tuple[str, List[Dict]]],
    properties: List[str] = [
        "query_index",
        "query_doc_id",
        "query",
        "rank",
        "cand_id",
        "cand_title",
        "cand_text",
    ],
    column_widths: List[Tuple[str, int]] = [
        ("query_index", 11),
        ("query_doc_id", 20),
        ("query", 50),
        ("rank", 5),
        ("cand_id", 20),
        ("cand_title", 50),
        ("cand_text", 70),
        ("relevance", 15),
    ],
    output_file_path: str = "annotations.xlsx",
):
    annotations_wb = Workbook()

    for result_name, result in results:
        xlsx_output_file = f"{result_name}.xlsx"
        result_df = pd.DataFrame(data=result)

        df = result_df[properties]
        df.to_excel(xlsx_output_file, index=False, engine="openpyxl")

        book = load_workbook(xlsx_output_file)
        sheet = book.active
        sheet.title = f"{result_name}"
        last_column = sheet.max_column + 1
        sheet.cell(row=1, column=last_column).value = "relevance"
        for row in range(2, sheet.max_row + 1):
            sheet.cell(row=row, column=last_column).value = "UNK"

        dv = DataValidation(
            type="list",
            formula1='"RELEVANT,IRRELEVANT,UNK"',
            allow_blank=False,
            showDropDown=True,
        )
        dv.error = "Your entry is not in the list"
        dv.errorTitle = "Invalid Entry"
        dv.prompt = "Please select from the list"
        dv.promptTitle = "List Selection"

        for column_index, col in enumerate(
            sheet.iter_cols(min_row=1, max_row=1, values_only=True)
        ):
            if col[0] == "relevance":
                break

        column_letter = sheet.cell(row=1, column=column_index + 1).column_letter
        validation_range = f"{column_letter}2:{column_letter}{sheet.max_row}"

        dv.add(validation_range)
        sheet.add_data_validation(dv)

        for text_column, width in column_widths:
            for column_index, col in enumerate(
                sheet.iter_cols(min_row=1, max_row=1, values_only=True)
            ):
                if col[0] == text_column:
                    col_letter = get_column_letter(column_index + 1)
                    # print(text_column, col_letter)
                    sheet.column_dimensions[col_letter].width = width
                    break

        border = Border(
            left=Side(border_style="thin", color="000000"),
            right=Side(border_style="thin", color="000000"),
            top=Side(border_style="thin", color="000000"),
            bottom=Side(border_style="thin", color="000000"),
        )

        for row in sheet.iter_rows(min_row=1, max_row=sheet.max_row, min_col=1):
            for cell in row:
                if row[0].row % 2 == 0:
                    cell.fill = PatternFill(fgColor="F3F3F3", fill_type="solid")

                cell.border = border
                cell.alignment = Alignment(
                    wrap_text=True, horizontal="left", vertical="center"
                )

        book.save(xlsx_output_file)

        new_sheet = annotations_wb.create_sheet(title=sheet.title)
        for row in sheet.iter_rows():
            for cell in row:
                new_cell = new_sheet.cell(
                    row=cell.row, column=cell.column, value=cell.value
                )
                if cell.has_style:
                    new_cell.font = cell.font.copy()
                    new_cell.border = cell.border.copy()
                    new_cell.fill = cell.fill.copy()
                    # new_cell.number_format = cell.number_format
                    # new_cell.protection = cell.protection.copy()
                    new_cell.alignment = cell.alignment.copy()

        for text_column, width in column_widths:
            for column_index, col in enumerate(
                new_sheet.iter_cols(min_row=1, max_row=1, values_only=True)
            ):
                if col[0] == text_column:
                    col_letter = get_column_letter(column_index + 1)
                    new_sheet.column_dimensions[col_letter].width = width
                    break

    annotations_wb.remove(annotations_wb.worksheets[0])
    annotations_wb.save(output_file_path)
