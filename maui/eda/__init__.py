"""

The module ``eda`` has a collection of functions to perform exploratory data analysis.


.. autosummary::
    :toctree: generated/

    card_summary
    heatmap_analysis
    stacked_bar_analysis
    histogram_analysis
    duration_analysis
    daily_distribution_analysis
    duration_distribution
    summary_report
    export_file_names_summary_pdf_leec


"""

from ._report import summary_report
from .eda import (
    card_summary,
    daily_distribution_analysis,
    duration_analysis,
    duration_distribution,
    export_file_names_summary_pdf_leec,
    heatmap_analysis,
    histogram_analysis,
    stacked_bar_analysis,
)

__all__ = [  # eda
    "card_summary",
    "heatmap_analysis",
    "stacked_bar_analysis",
    "histogram_analysis",  # deprecated alias, removed in 0.3.0
    "duration_analysis",
    "daily_distribution_analysis",
    "duration_distribution",
    "summary_report",
    "export_file_names_summary_pdf_leec",  # deprecated, removed in 0.3.0
]
