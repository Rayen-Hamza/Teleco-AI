"""Markdown rendering of result tables (shared by the retrieval and generation reports)."""

from collections.abc import Sequence

import pandas

MISSING = "–"


def _cell(value: object, digits: int) -> str:
    if value is None or (isinstance(value, float) and pandas.isna(value)):
        return MISSING
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(
    df: pandas.DataFrame,
    best: Sequence[str] = (),
    lowest: Sequence[str] = (),
    digits: int = 3,
) -> str:
    """`df` as a markdown table: floats rounded; best value of each `best` column in bold.

    `best` columns are higher-is-better, `lowest` columns lower-is-better; ties are all bold.
    """
    cells = df.map(lambda value: _cell(value, digits))
    for column, pick in [*((c, max) for c in best), *((c, min) for c in lowest)]:
        values = pandas.to_numeric(df[column], errors="coerce").round(digits)
        if values.notna().any():
            winner = pick(values.dropna())
            cells.loc[values == winner, column] = "**" + cells.loc[values == winner, column] + "**"
    return cells.to_markdown(index=False, disable_numparse=True)
