"""Check an HTML page on a phone, a tablet and a desktop, and take screenshots.

It needs Google Chrome, and playwright, which is not a dependency of maui:

    uvx --with playwright python .claude/skills/maui-design/scripts/check_html.py \
        report.html screenshots/

It fails if the page is wider than the screen, a text is smaller than 14 px (11 px in
a plot), text is cut, a finger on a plot does not scroll the page, or the console has errors.
Look at the screenshots too: a script does not see everything.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

SCREENS = {"phone": (360, 740), "tablet": (768, 1024), "desktop": (1280, 800)}

# Chrome without a window does not tell the page that it has a touch screen.
TOUCH_SCREEN = """
const matchMediaOfChrome = window.matchMedia.bind(window);
window.matchMedia = (query) =>
  query === "(hover: none)"
    ? { matches: true, addEventListener() {}, addListener() {} }
    : matchMediaOfChrome(query);
"""

FIND_PROBLEMS = """() => {
  const problems = [];
  const width = document.documentElement.clientWidth;
  if (document.documentElement.scrollWidth > width)
    problems.push(`the page is ${document.documentElement.scrollWidth} px wide`);
  for (const element of document.querySelectorAll("body *")) {
    const text = [...element.childNodes].some(
      (node) => node.nodeType === 3 && node.data.trim());
    const box = element.getBoundingClientRect();
    if (!box.width || element.closest("script, style, .modebar")) continue;
    const name = `"${element.textContent.trim().slice(0, 40)}"`;
    const style = getComputedStyle(element);
    const wide = element.scrollWidth > element.clientWidth + 1;
    const tall = element.scrollHeight > element.clientHeight + 2;
    if (name !== '""' && ((wide && style.overflowX !== "visible")
        || (tall && style.overflowY !== "visible")))
      problems.push(`${name} is cut by its own box`);
    if (!text) continue;
    const size = parseFloat(style.fontSize);
    if (size < (element.closest(".js-plotly-plot") ? 11 : 14))
      problems.push(`${name} has ${size} px`);
    if (box.left < -1 || box.right > width + 1)
      problems.push(`${name} goes from ${box.left | 0} to ${box.right | 0} px`);
  }
  return problems;
}"""


def scroll_over_plot(page):
    """Swipe over the first plot, and return if the page scrolled."""
    plot = page.locator(".js-plotly-plot .nsewdrag").first
    plot.scroll_into_view_if_needed()
    box = plot.bounding_box()
    x = box["x"] + box["width"] / 2
    y = min(box["y"] + box["height"] / 2, page.viewport_size["height"] - 20)
    before = page.evaluate("scrollY")
    below = (
        page.evaluate("document.documentElement.scrollHeight - innerHeight") - before
    )
    if max(before, below) < 50:
        return True  # the whole page is on the screen
    direction = 1 if below >= 50 else -1
    session = page.context.new_cdp_session(page)

    def touch(kind, *points):
        session.send(
            "Input.dispatchTouchEvent", {"type": kind, "touchPoints": list(points)}
        )
        page.wait_for_timeout(16)

    touch("touchStart", {"x": x, "y": y})
    for step in range(1, 11):
        touch("touchMove", {"x": x, "y": y - 20 * step * direction})
    touch("touchEnd")
    page.wait_for_timeout(400)
    return abs(page.evaluate("scrollY") - before) >= 50


def check(browser, url, name, size, directory):
    """Return the problems of the page on one screen, and save a screenshot."""
    touch = name != "desktop"
    context = browser.new_context(
        viewport={"width": size[0], "height": size[1]},
        is_mobile=touch,
        has_touch=touch,
        device_scale_factor=2 if touch else 1,
    )
    page = context.new_page()
    if touch:
        page.add_init_script(TOUCH_SCREEN)
    errors = []
    page.on("pageerror", lambda error: errors.append(f"script error: {error}"))
    page.on(
        "console",
        lambda message: (
            message.type == "error" and errors.append(f"console error: {message.text}")
        ),
    )
    page.goto(url)
    page.wait_for_timeout(2000)
    page.screenshot(path=directory / f"{name}.png", full_page=True)
    problems = page.evaluate(FIND_PROBLEMS)
    if touch and page.locator(".js-plotly-plot .nsewdrag").count():
        if not scroll_over_plot(page):
            problems.append("a finger on a plot does not scroll the page")
    context.close()
    return errors + problems


def main(path, directory):
    """Check the page on every screen, and return the exit code."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    failed = False
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name, size in SCREENS.items():
            problems = check(
                browser, Path(path).resolve().as_uri(), name, size, directory
            )
            print(f"{name} ({size[0]} px): {'ok' if not problems else ''}")
            for problem in problems:
                print(f"  - {problem}")
            failed = failed or bool(problems)
        browser.close()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
