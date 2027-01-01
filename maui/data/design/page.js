// For the HTML pages of maui, at the end of the body. On a touch screen, a finger on
// a plot scrolls the page, instead of zooming the plot.
if (window.matchMedia("(hover: none)").matches) {
  document.documentElement.classList.add("maui-touch");
  document.querySelectorAll(".js-plotly-plot").forEach((plot) => {
    window.Plotly.relayout(plot, { dragmode: false });
  });
}
