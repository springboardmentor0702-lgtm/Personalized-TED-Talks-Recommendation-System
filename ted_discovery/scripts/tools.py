"""Shared Playwright helpers for the CURIO browser scripts."""
import time
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8640"
VIEWPORTS = {"desktop": (1440, 900), "tablet": (768, 1024), "mobile": (390, 844)}


def launch(pw, os_scheme="dark", size=(1440, 900), reduced=False):
    b = pw.chromium.launch()
    ctx = b.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme=os_scheme,
                        reduced_motion="reduce" if reduced else "no-preference", device_scale_factor=1)
    return b, ctx


def wait_ready(page, extra=1.2):
    page.wait_for_selector('[data-testid="stMain"]', timeout=30000)
    try:
        page.wait_for_selector('[data-testid="stSpinner"]', state="detached", timeout=30000)
    except Exception:
        pass
    time.sleep(extra)


def goto(page, path, base=BASE, extra=1.5):
    page.goto(base + path, wait_until="domcontentloaded")
    wait_ready(page, extra)


def set_theme(page, want):
    """Click the in-app toggle until the app theme equals `want` ('light'|'dark')."""
    page.wait_for_function("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim()!==''", timeout=30000)
    time.sleep(0.8)
    cur = page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
    is_dark = cur == "#040109"
    if (want == "dark") != is_dark:
        page.locator(".st-key-theme_toggle button:visible").first.click()
        time.sleep(1.5)


def nav(page, path, base=BASE, extra=1.2):
    """In-app navigation (keeps session state): click the page link whose href ends with `path`."""
    k = path.strip("/")
    # the hidden sidebar nav also contains these links; click the one the visitor can actually see
    page.locator(f'a[href="{k}"]:visible, a[href$="/{k}"]:visible').first.click()
    wait_ready(page, extra)


SUBMIT = '[data-testid="stFormSubmitButton"] button'


def auth_view(page, view="login", base=BASE):
    """Open the single authentication page and switch to a view by clicking its tab (no page navigation)."""
    goto(page, "/login", base, 1.8)
    if view in ("login", "signup"):
        page.locator(f".st-key-tab_{view} button").click(); time.sleep(1.2)
