"""Capture screenshots + a short demo GIF of the Streamlit pilot UI (docs/figures/w4_ui_*.png, w4_demo.gif).

Usage (dev tool, not needed to run IRM):
    pip install playwright                       # drives the locally installed Microsoft Edge, no browser download
    streamlit run app/streamlit_app.py --server.headless true --server.address localhost --server.port 8599
    python scripts/capture_ui_demo.py [--url http://localhost:8599] [--question "..."]
The update flow uses the offline text-layer extractor, so it makes no API call. The assistant answer is
an API call unless the same question is already in the response cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--question", default="Who has built an online marketplace or web shop?")
    a = ap.parse_args()
    frames: list[Path] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})

        def shot(name: str):
            f = FIG / f"w4_ui_{name}.png"
            page.screenshot(path=str(f), full_page=False)
            frames.append(f)
            print("saved", f.name)

        page.goto(a.url)
        page.get_by_text("Review queue").wait_for(timeout=180_000)
        shot("1_start")
        page.get_by_text("textlayer", exact=True).click()
        page.get_by_role("button", name="Process resume").click()
        page.get_by_text("Matched employee").wait_for(timeout=120_000)
        page.wait_for_timeout(2500)
        shot("2_changes_proposed")
        # tick two rows in the review queue (checkbox column of the data editor), then approve the rest in bulk
        grid = page.locator("[data-testid='stDataFrame'], [data-testid='stDataEditor']").first
        box = grid.bounding_box()
        if box:
            for i in range(2):
                page.mouse.click(box["x"] + box["width"] - 53, box["y"] + 53 + 35 * i)
                page.wait_for_timeout(600)
        page.wait_for_timeout(800)
        shot("3_selected")
        page.get_by_role("button", name="Approve all unflagged").click()
        page.wait_for_timeout(3500)
        page.get_by_text("Audit trail (latest").click()
        page.wait_for_timeout(1500)
        shot("4_approved_audit")

        page.get_by_role("tab", name="2. Ask IRM").click()
        page.wait_for_timeout(1500)
        page.get_by_placeholder("Ask about skills").fill(a.question)
        page.keyboard.press("Enter")
        page.get_by_text("route:").wait_for(timeout=300_000)
        page.wait_for_timeout(1500)
        shot("5_answer")
        page.get_by_placeholder("Ask about skills").fill("What is Le Kien Minh's monthly income?")
        page.keyboard.press("Enter")
        page.get_by_text("I can't help with that").first.wait_for(timeout=120_000)
        page.wait_for_timeout(1000)
        shot("6_guardrail")
        page.get_by_role("tab", name="3. Evaluation").click()
        page.wait_for_timeout(2500)
        shot("7_evaluation")
        browser.close()

    imgs = [Image.open(f).convert("RGB").resize((1200, 750)) for f in frames]
    gif = FIG / "w4_demo.gif"
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=2200, loop=0, optimize=True)
    print("saved", gif.name, f"({gif.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
