"""Capture screenshots of every dashboard page with headless Chrome/Edge (Selenium).

    streamlit run app/streamlit_app.py --server.port 8599 &
    python scripts/capture_screenshots.py --url http://localhost:8599 --out reports/screenshots

Development aid used for the visual inspection of the dashboard; not needed to run the app.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

PAGES = ["Overview", "Forecast Explorer", "Peak Analytics", "Model Evaluation", "Zone Diagnostics", "Explainability", "Beyond the Data", "Methodology & Limitations"]


def make_driver(browser: str, width: int, height: int):
    if browser == "edge":
        opts = webdriver.EdgeOptions()
        opts.add_argument("--headless=new")
        drv = webdriver.Edge(options=opts)
    else:
        opts = webdriver.ChromeOptions()
        opts.add_argument("--headless=new")
        opts.add_argument("--hide-scrollbars")
        drv = webdriver.Chrome(options=opts)
    drv.set_window_size(width, height)
    return drv


def wait_ready(drv, timeout: int = 90) -> None:
    WebDriverWait(drv, timeout).until(lambda d: d.find_elements(By.CSS_SELECTOR, '[data-testid="stSidebar"]'))
    time.sleep(2)
    for _ in range(timeout):
        running = drv.find_elements(By.CSS_SELECTOR, '[data-testid="stStatusWidget"]')
        if not running:
            break
        time.sleep(1)
    time.sleep(2.5)


def fit_height(drv, width: int) -> None:
    """Resize the window so the whole main block is visible (Streamlit scrolls inside its own container)."""
    h = drv.execute_script("var m=document.querySelector('[data-testid=\"stMain\"]'); return m ? m.scrollHeight : document.body.scrollHeight;")
    drv.set_window_size(width, int(h) + 140)
    time.sleep(1.5)


def snap(drv, path: Path, width: int) -> None:
    fit_height(drv, width)
    drv.save_screenshot(str(path))
    print("saved", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default="reports/screenshots")
    ap.add_argument("--browser", default="chrome", choices=["chrome", "edge"])
    ap.add_argument("--width", type=int, default=1500)
    ap.add_argument("--height", type=int, default=1100)
    ap.add_argument("--pages", nargs="+", default=None, help="capture only these pages (default: all)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    drv = make_driver(a.browser, a.width, a.height)
    try:
        drv.get(a.url)
        wait_ready(drv)
        for i, page in enumerate(PAGES, 1):
            if a.pages and page not in a.pages:
                continue
            drv.set_window_size(a.width, a.height)
            drv.find_element(By.XPATH, f"//*[@data-testid='stSidebar']//label[.//p[normalize-space()='{page}']]").click()
            wait_ready(drv)
            stem = f"{i}_{page.split()[0].lower()}"
            snap(drv, out / f"{stem}.png", a.width)
            tabs = drv.find_elements(By.CSS_SELECTOR, 'button[role="tab"]')
            for j in range(1, len(tabs)):
                drv.find_elements(By.CSS_SELECTOR, 'button[role="tab"]')[j].click()
                time.sleep(2.5)
                snap(drv, out / f"{stem}_tab{j + 1}.png", a.width)
    finally:
        drv.quit()


if __name__ == "__main__":
    main()
