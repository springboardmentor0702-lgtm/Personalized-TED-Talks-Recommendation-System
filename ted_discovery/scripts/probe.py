from playwright.sync_api import sync_playwright
from tools import *
with sync_playwright() as pw:
    b, ctx = launch(pw, "light", VIEWPORTS["tablet"])
    p = ctx.new_page(); goto(p, "/", extra=3)
    for step in range(2):
        p.locator(".st-key-nav_menu button").first.click(); time.sleep(.6)
        p.locator('.st-key-nav_menu_body a[href="discover"], .st-key-nav_menu_body a[href$="/discover"]').first.click(); wait_ready(p, 1.5)
        L = p.locator(".st-key-topic_grid button").first
        print([ (round(L.bounding_box()["y"],1)) for _ in range(5) if not time.sleep(.3)], p.url)
        p.locator(".st-key-nav_menu button").first.click(); time.sleep(.6)
        p.locator('.st-key-nav_menu_body a[href="library"], .st-key-nav_menu_body a[href$="/library"]').first.click(); wait_ready(p, 1.5)
    b.close()
