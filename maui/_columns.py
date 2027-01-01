"""Private helpers that read the categories and the dates of a plot."""

import numpy as np
import pandas as pd


def _unused_label(label: str, labels) -> str:
    """Return `label`, with more parentheses if one of `labels` is the same."""
    while label in labels:
        label = f"({label})"
    return label


def _label_groups(values: pd.Series) -> pd.Categorical:
    """Return the text label of each value, with missing values as the last group.

    The groups are in the order in which they first appear in `values`.
    """
    codes, uniques = pd.factorize(values)
    # 1 and "1" have the same label, so they are the same group.
    merged, labels = pd.factorize(np.array([str(v) for v in uniques], dtype=object))
    labels = list(labels)
    # The code of a missing value is -1, the last position.
    codes = np.append(merged, len(labels))[codes]
    if (codes == len(labels)).any():
        labels.append(_unused_label("(missing)", labels))
    return pd.Categorical.from_codes(codes, labels)


def _sort_categories(values: pd.Series) -> tuple[pd.Series, list, str | None]:
    """Return the categories to plot, one per value, their order and axis type.

    The values stay as they are if they can be sorted. If some are missing, or
    their types are mixed, they become text, with the missing ones last. Their
    axis must then be a category one: plotly may take "10" for a number, and
    leave the other texts out. If not, plotly chooses the type (None).
    """
    order = values.dropna().drop_duplicates().tolist()
    try:
        order = sorted(order)
        as_text = values.hasnans
    except TypeError:
        order = sorted(order, key=str)
        as_text = True
    if not as_text:
        return values, order, None
    groups = _label_groups(values)
    # 1 and "1" have the same label.
    order = list(dict.fromkeys(str(value) for value in order))
    # What is left is the label of the missing values.
    order += groups.categories[len(order) :].tolist()
    return pd.Series(groups.astype(object), index=values.index), order, "category"


def _parse_unique(values: pd.Series, parse) -> np.ndarray:
    """Return what `parse` makes of the text of each value.

    It parses each distinct value once. Missing values stay missing.
    """
    if values.dtype == object:
        # Timestamps of the same instant in two time zones are equal, but their
        # local days and times are not.
        values = values.map(str, na_action="ignore")
    codes, uniques = pd.factorize(values)
    # The code of a missing value is -1, which is not in the index.
    return parse(pd.Series(uniques).astype(str)).reindex(codes).to_numpy()


def _parse_days(dates: pd.Series) -> np.ndarray:
    """Return the day of each date, or NaT if it is not valid."""
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_localize(None)
    if pd.api.types.is_datetime64_dtype(dates):
        return dates.dt.normalize().to_numpy()

    def parse(text):
        day = text.str.split(r"[T ]", n=1, regex=True).str[0]
        return pd.to_datetime(day, format="%Y-%m-%d", errors="coerce")

    return _parse_unique(dates, parse)
