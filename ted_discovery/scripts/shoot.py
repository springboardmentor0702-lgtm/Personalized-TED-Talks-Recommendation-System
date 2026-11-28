"""Capture screenshots: python scripts/shoot.py <base_url> <out_dir>"""
import sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8599"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "shots"); OUT.mkdir(parents=True, exist_ok=True)
VIEWS = {"1440": (1440, 900), "1280": (1280, 800), "768": (768, 1024), "390": (390, 844), "320": (320, 640)}

def shoot(page, name, full=True, wait=2500):
    time.sleep(wait / 1000)
    if full:  # Streamlit scrolls inside stMain, so grow the viewport to the content height
        h = page.evaluate("()=>Math.ceil(document.querySelector('[data-testid=stMain]').scrollHeight)")
        w = page.viewport_size["width"]
        page.set_viewport_size({"width": w, "height": min(max(h, 600), 6000)})
        time.sleep(0.8)
    page.screenshot(path=str(OUT / f"{name}.png"))

if __name__ == "__main__":
    pages = sys.argv[3].split(",") if len(sys.argv) > 3 else ["", "discover", "library", "insights", "about", "help"]
    sizes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["1440"]
    themes = sys.argv[5].split(",") if len(sys.argv) > 5 else ["dark", "light"]
    with sync_playwright() as p:
        b = p.chromium.launch()
        for th in themes:
            for sz in sizes:
                w, h = VIEWS[sz]
                ctx = b.new_context(viewport={"width": w, "height": h}, color_scheme=th)
                pg = ctx.new_page()
                for path in pages:
                    pg.set_viewport_size({"width": w, "height": h})
                    pg.goto(f"{BASE}/{path}")
                    pg.wait_for_selector('[data-testid="stMainBlockContainer"]', timeout=30000)
                    shoot(pg, f"{th}_{sz}_{path or 'home'}", full=bool(path), wait=3500 if path else 2500)
                ctx.close()
        b.close()
