"""Capture screenshots from the RUNNING Streamlit app (Playwright + Chromium)."""
import subprocess, sys, time, urllib.parse
from playwright.sync_api import sync_playwright
import config as C

PORT = 8599
BASE = f"http://localhost:{PORT}"


def q(sample, auto):
    return f"{BASE}/?sample={urllib.parse.quote(sample)}" + ("&auto=1" if auto else "")


def main():
    C.SHOT_DIR.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
                            "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                           cwd=str(C.ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(8)
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 2700}, device_scale_factor=1.5)

            def open_(url, wait_text=None):
                pg.goto(url); pg.wait_for_selector("text=News headline", timeout=60000)
                if wait_text:
                    pg.wait_for_selector(f"text={wait_text}", timeout=90000)
                time.sleep(2.0)

            def shot(name, full=False, clip_sel=None):
                path = str(C.SHOT_DIR / f"{name}.png")
                if clip_sel:
                    pg.locator(clip_sel).first.screenshot(path=path)
                else:
                    pg.screenshot(path=path, full_page=full)
                print("saved", path)

            open_(BASE); shot("01_home_page")
            open_(q("Tamil - Misleading", False)); shot("02_tamil_input")
            open_(q("Tamil - Misleading", True), "Classification result"); shot("03_tamil_prediction", full=True)
            open_(q("English - Fabricated", False)); shot("04_english_input")
            open_(q("English - Fabricated", True), "Classification result"); shot("05_english_prediction", full=True)
            for nm, smp in [("06_authentic_classification", "English - Authentic"),
                            ("07_misleading_classification", "English - Misleading"),
                            ("08_fabricated_classification", "Tamil - Fabricated")]:
                open_(q(smp, True), "Classification result"); shot(nm, full=True)
            open_(q("English - Authentic", True), "Classification result")
            shot("09_confidence_distribution", clip_sel="div[data-testid='stHorizontalBlock']:has-text('Class probability distribution')")
            open_(q("Tamil - Authentic", True), "Classification result")
            shot("10_evidence_retrieval", full=True)
            a = pg.get_by_role("heading", name="Evidence consistency").bounding_box()
            z = pg.get_by_role("heading", name="Source credibility indicators").bounding_box()
            pg.screenshot(path=str(C.SHOT_DIR / "11_evidence_consistency.png"),
                          clip=dict(x=a["x"] - 10, y=a["y"] - 10, width=1000, height=z["y"] - a["y"] - 10))
            pg.get_by_role("tab", name="Evaluation dashboard").click(); time.sleep(3); shot("12_evaluation_dashboard", full=True)
            b.close()
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
