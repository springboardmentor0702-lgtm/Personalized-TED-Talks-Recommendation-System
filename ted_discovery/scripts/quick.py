import sys
from playwright.sync_api import sync_playwright
from tools import *
path, theme, vp, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with sync_playwright() as pw:
    b, ctx = launch(pw, theme, VIEWPORTS[vp])
    p = ctx.new_page()
    goto(p, path)
    set_theme(p, theme)
    p.screenshot(path=out, full_page=(vp != "none"))
    print(p.evaluate("document.documentElement.scrollWidth"), p.evaluate("innerWidth"))
    b.close()
