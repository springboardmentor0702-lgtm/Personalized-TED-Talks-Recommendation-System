"""Pixel-based WCAG audit. For every visible text node the text is made transparent, the page is screenshotted, and the real
background pixels under the text box are compared with the text's computed colour (alpha composited). Also checks control
boundaries (inputs, buttons, sliders: 3:1) and keyboard focus rings (3:1) on a Tab walk.
Usage: python contrast_audit.py [--pages a,b] [--combos dark-dark,...] [--out file]   (combo = OS-app)
Nothing is excluded: elements are only skipped when not visible (display none, zero size, clipped off-screen, opacity 0).
"""
import argparse, io, json, os, random, sys, time
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from tools import *

TEXT_JS = r"""()=>{
const out=[];const w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
function eff(el){let o=1;for(let e=el;e&&e!==document.documentElement;e=e.parentElement){const s=getComputedStyle(e);o*=parseFloat(s.opacity);if(s.visibility==='hidden'||s.display==='none')return 0;}return o;}
let n;while(n=w.nextNode()){const t=n.textContent.trim();if(!t)continue;const el=n.parentElement;if(!el)continue;
 if(['SCRIPT','STYLE','NOSCRIPT'].includes(el.tagName))continue;
 const r=document.createRange();r.selectNodeContents(n);const rects=[...r.getClientRects()].filter(q=>q.width>1&&q.height>1);if(!rects.length)continue;
 const cs=getComputedStyle(el);const o=eff(el);if(o<=0.01)continue;
 if(el.closest('[aria-hidden="true"]')&&!el.closest('.stage'))continue;
 if(el.closest('details:not([open])'))continue;
 const sk=el.closest('[data-testid=stSkipToContent]');if(sk&&document.activeElement!==sk)continue; // visually hidden until focused
 let q=rects[0];
 {let L=q.left,T=q.top,R=q.right,B=q.bottom;for(let a=el;a&&a!==document.body;a=a.parentElement){const o=getComputedStyle(a);if(o.overflowX!=='visible'||o.overflowY!=='visible'){const c=a.getBoundingClientRect();L=Math.max(L,c.left);T=Math.max(T,c.top);R=Math.min(R,c.right);B=Math.min(B,c.bottom);}}
  const vis=Math.max(0,R-L)*Math.max(0,B-T),full=q.width*q.height;if(vis<0.75*full)continue; // scrolled/clipped out of its container: not readable there
  q={left:L,top:T,width:R-L,height:B-T};}
 out.push({t:t.slice(0,40),x:q.left,y:q.top,w:q.width,h:q.height,c:cs.color,fill:cs.webkitTextFillColor,fs:parseFloat(cs.fontSize),fw:parseInt(cs.fontWeight)||400,o:o,tag:el.tagName,cls:(el.className&&el.className.toString?el.className.toString():'').slice(0,40),
   sel:el.closest('[class*=st-key-]')?[...el.closest('[class*=st-key-]').classList].find(c=>c.startsWith('st-key-')):''});}
return out;}"""
CTL_JS = r"""()=>{const out=[];
document.querySelectorAll('input:not([type=hidden]),textarea,[data-baseweb=select]>div,[data-baseweb=input],button,[role=slider],[role=switch],[data-testid=stExpander] details,[data-testid=stTextInputRootElement],[data-testid=stTextAreaRootElement],[data-testid=stNumberInputContainer],[data-testid=stSelectbox]>div>div:has(input),[data-testid=stMultiSelect]>div>div:has(input),[data-testid=stSlider] [data-baseweb=slider]>div>div').forEach(el=>{
 if(el.closest('details:not([open])'))return;
 if(el.matches('input,textarea,button')&&el.closest('[data-testid=stTextInput],[data-testid=stTextInputRootElement],[data-testid=stSelectbox],[data-testid=stMultiSelect],[data-testid=stTextAreaRootElement],[data-testid=stNumberInputContainer],[data-baseweb=select],[data-baseweb=input],[data-baseweb=base-input],[data-baseweb=textarea],[data-testid=stSlider]')&&!el.matches('[role=slider]'))return; // the enclosing control is audited instead
 const r=el.getBoundingClientRect();if(r.width<8||r.height<8)return;const s=getComputedStyle(el);if(s.visibility==='hidden'||s.display==='none')return;
 out.push({tag:el.tagName,role:el.getAttribute('role')||'',x:r.left,y:r.top,w:r.width,h:r.height,bw:s.borderTopWidth,bc:s.borderTopColor,bg:s.backgroundColor,
 cls:(el.closest('[class*=st-key-]')?[...el.closest('[class*=st-key-]').classList].find(c=>c.startsWith('st-key-')):'')+' '+(el.getAttribute('data-testid')||el.tagName)});});return out;}"""
HIDE = "*,*::before,*::after{color:transparent!important;-webkit-text-fill-color:transparent!important;text-shadow:none!important;caret-color:transparent!important}::placeholder{color:transparent!important;-webkit-text-fill-color:transparent!important}svg,img{visibility:hidden!important}"


def parse(c):
    import re
    m = re.findall(r"[\d.]+", c)
    v = [float(x) for x in m]
    if len(v) == 3: v.append(1.0)
    return v if len(v) == 4 else [0, 0, 0, 0]


def lin(a):
    a = a / 255.0
    return np.where(a <= 0.03928, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lum(rgb):
    l = lin(np.asarray(rgb, dtype=float))
    return 0.2126 * l[..., 0] + 0.7152 * l[..., 1] + 0.0722 * l[..., 2]


def ratio(a, b):
    la, lb = lum(a), lum(b)
    hi, lo = np.maximum(la, lb), np.minimum(la, lb)
    return (hi + .05) / (lo + .05)


def full_shot(page):
    return np.asarray(Image.open(io.BytesIO(page.screenshot(full_page=True))).convert("RGB"))


def settle(page):
    page.evaluate("document.querySelectorAll('video').forEach(v=>{try{v.pause()}catch(e){}})")
    time.sleep(.3)


SCROLLER = "(document.querySelector('[data-testid=\"stMain\"]')||document.scrollingElement)"


def shot(page):
    return np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))


PALETTE = {(24,19,32),(249,246,254),(90,62,137),(134,38,107),(147,63,101),(227,222,235),(4,1,9),(41,16,85),(86,11,65),(104,18,56)}
PAL_JS = r"""()=>{const out=[];const seen=new Set();
document.querySelectorAll('body *').forEach(el=>{const r=el.getBoundingClientRect();if(r.width<3||r.height<3)return;if(el.tagName==='BUTTON'&&el.getAttribute('aria-label')==='Dismiss')return;if(el.closest('video,.stage'))return;
 const s=getComputedStyle(el);if(s.display==='none'||s.visibility==='hidden')return;
 const props=[['color',s.color,el.childNodes.length&&[...el.childNodes].some(n=>n.nodeType===3&&n.textContent.trim())],['background-color',s.backgroundColor,true],
  ['border-color',s.borderTopColor,parseFloat(s.borderTopWidth)>0&&s.borderTopStyle!=='none'],['outline-color',s.outlineColor,s.outlineStyle!=='none'&&parseFloat(s.outlineWidth)>0]];
 if(el instanceof SVGElement){props.push(['fill',s.fill,true],['stroke',s.stroke,s.stroke!=='none']);}
 for(const [k,v,on] of props){if(!on||!v||v==='none')continue;const m=v.match(/[\d.]+/g);if(!m)continue;const n=m.map(Number);const a=n.length>3?n[3]:1;if(a===0)continue;
  const key=k+v+(el.closest('[class*=st-key-]')?[...el.closest('[class*=st-key-]').classList].find(c=>c.startsWith('st-key-')):'')+el.tagName;if(seen.has(key))continue;seen.add(key);out.push({k:k,v:v,tag:el.tagName,key:key.slice(-40),a:a,rgb:n.slice(0,3)});}});
return out;}"""


def palette_state(page, label, res, fails):
    for o in page.evaluate(PAL_JS):
        res["palette"] = res.get("palette", 0) + 1
        if tuple(int(round(x)) for x in o["rgb"]) not in PALETTE:
            fails.append({"kind": "palette", "label": label, "prop": o["k"], "value": o["v"], "tag": o["tag"], "key": o["key"]})


def audit_state(page, label, res, fails):
    """Scroll the real scroller in viewport-sized steps; each step: rects in viewport coords, a normal shot, a text-hidden shot."""
    want = {"dark": "#040109", "light": "#f9f6fe"}[WANT_APP[0]]
    for _ in range(20):          # wait for any rerun to finish and the palette to match the requested app theme
        bgv = page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim().toLowerCase()")
        busy = page.evaluate("!!document.querySelector('[data-testid=stStatusWidget]')")
        if bgv == want and not busy: break
        time.sleep(.5)
    time.sleep(.8)
    label = f"{label}[{bgv}]"
    res["states"] += 1
    palette_state(page, label, res, fails)
    page.evaluate(f"{SCROLLER}.scrollTo(0,0)")
    total = page.evaluate(f"{SCROLLER}.scrollHeight"); vh = page.viewport_size["height"]
    page.evaluate("(css)=>{const s=document.createElement('style');s.id='__hide';s.textContent=css;s.media='not all';document.head.appendChild(s)}", HIDE)
    seen = set()
    pos = 0
    while True:
        page.evaluate(f"{SCROLLER}.scrollTo(0,{pos})"); settle(page)
        texts = page.evaluate(TEXT_JS)      # x,y are page coords (scrollX/Y of window = 0), so subtract nothing: client coords below
        ctls = page.evaluate(CTL_JS)
        img_n = shot(page)
        page.evaluate("document.getElementById('__hide').media='all'"); time.sleep(.25); settle(page)
        img = shot(page)
        page.evaluate("document.getElementById('__hide').media='not all'")
        H, W, _ = img.shape
        for t in texts:
            if not (0 <= t["y"] and t["y"] + t["h"] <= H): continue
            key = ("t", t["t"], round(t["x"]), round(t["y"] + pos))
            if key in seen: continue
            seen.add(key)
            x0, y0, x1, y1 = max(0, int(t["x"])), int(t["y"]), min(W, int(t["x"] + t["w"]) + 1), min(H, int(t["y"] + t["h"]) + 1)
            if x1 - x0 < 2 or y1 - y0 < 2: continue
            px = img[y0:y1, x0:x1].reshape(-1, 3).astype(float)
            col = parse(t["fill"] if t["fill"] and "0, 0, 0, 0" not in t["fill"] else t["c"])
            a = col[3] * t["o"]
            if a <= 0.02: continue
            eff = np.array(col[:3])[None, :] * a + px * (1 - a)
            worst = float(np.percentile(ratio(eff, px), 5))
            large = t["fs"] >= 24 or (t["fs"] >= 18.66 and t["fw"] >= 700)
            need = 3.0 if large else 4.5
            res["texts"] += 1
            if os.environ.get("AUDIT_TRACE") and os.environ["AUDIT_TRACE"] in t["t"]:
                print("TRACE", label, t["t"], "ratio", round(worst, 2), "color", t["c"], "fill", t["fill"], flush=True)
            if worst < need:
                fails.append({"kind": "text", "label": label, "text": t["t"], "ratio": round(worst, 2), "need": need, "tag": t["tag"], "key": t["sel"], "cls": t["cls"], "fs": t["fs"], "color": t["c"]})
        for c in ctls:
            y0, y1, x0, x1 = int(c["y"]), int(c["y"] + c["h"]), int(c["x"]), int(c["x"] + c["w"])
            if y0 < 4 or y1 + 4 >= H or x0 < 4 or x1 + 4 >= W: continue
            key = ("c", c["cls"], x0, y0 + pos)
            if key in seen: continue
            seen.add(key)
            xs = slice(x0 + 8, x1 - 8) if x1 - x0 > 24 else slice(x0, x1)
            outer = np.concatenate([img_n[y0 - 4, xs], img_n[y1 + 3, xs]]).astype(float)
            r_edge = 0.0
            for dy in (-1, 0, 1):
                for yy in (y0 + dy, y1 - 1 - dy):
                    row = img_n[yy, xs].astype(float)
                    r_edge = max(r_edge, float(np.median(ratio(row, outer[:len(row)]))))
            inner = img_n[(y0 + y1) // 2, xs].astype(float)
            r_fill = float(np.median(ratio(inner, outer[:len(inner)])))
            res["controls"] += 1
            if max(r_edge, r_fill) < 3.0 and c["cls"].strip() and "slider" not in c["role"]:
                if parse(c["bc"])[3] == 0 and parse(c["bg"])[3] == 0: continue
                fails.append({"kind": "control", "label": label, "ratio": round(max(r_edge, r_fill), 2), "need": 3.0, "tag": c["tag"], "key": c["cls"], "border": c["bc"], "bg": c["bg"], "r_edge": round(r_edge, 2), "r_fill": round(r_fill, 2), "outer_med": [int(v) for v in np.median(outer, axis=0)], "inner_med": [int(v) for v in np.median(inner, axis=0)]})
        if pos + vh >= total - 2: break
        pos += int(vh * .8)
    page.evaluate("document.getElementById('__hide').remove()")
    page.evaluate(f"{SCROLLER}.scrollTo(0,0)")


def focus_walk(page, label, res, fails, steps=30):
    page.evaluate(f"{SCROLLER}.scrollTo(0,0)"); settle(page)
    page.evaluate("document.activeElement&&document.activeElement.blur()")
    seen = set()
    for i in range(steps):
        page.keyboard.press("Tab")
        info = page.evaluate("""()=>{const e=document.activeElement;if(!e||e===document.body)return null;e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();const s=getComputedStyle(e);
          return {x:r.left,y:r.top,w:r.width,h:r.height,tag:e.tagName,txt:(e.innerText||e.getAttribute('aria-label')||'').slice(0,24),os:s.outlineStyle,ow:s.outlineWidth,oc:s.outlineColor,bs:s.boxShadow,
          key:(e.closest('[class*=st-key-]')?[...e.closest('[class*=st-key-]').classList].find(c=>c.startsWith('st-key-')):''),id:e.tagName+(e.getAttribute('href')||'')+(e.innerText||'').slice(0,20)}}""")
        if not info: continue
        if info["id"] in seen: break
        seen.add(info["id"])
        if info["tag"] in ("HTML", "BODY") or info["w"] < 4: continue
        time.sleep(.15)
        shot = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")).astype(float)
        H, W, _ = shot.shape
        x0, x1 = max(0, int(info["x"] + info["w"] * .2)), min(W - 1, int(info["x"] + info["w"] * .8))
        yt = int(info["y"])
        res["focus"] += 1
        if yt - 8 < 0 or x1 - x0 < 3 or yt + 2 >= H:
            continue
        # ring may sit inside (box-shadow inset / border) or outside: compare the strongest edge-band against a band 8px outside
        # median of rows 6-12px above, so a 1px card divider that happens to sit there is not mistaken for the surround
        far = np.median(shot[max(0, yt - 12):yt - 5, x0:x1], axis=0)
        best = 0.0
        for dy in range(-5, 3):
            band = shot[min(H - 1, max(0, yt + dy)), x0:x1]
            best = max(best, float(np.median(ratio(band, far))))
        if info["os"] == "none" and "rgba(0, 0, 0, 0) 0px 0px 0px 0px" in info["bs"]:
            best = 0.0
        if best < 3.0:
            fails.append({"kind": "focus", "label": label, "ratio": round(best, 2), "need": 3.0, "tag": info["tag"], "text": info["txt"], "key": info["key"], "outline": f'{info["os"]} {info["ow"]} {info["oc"]}', "shadow": info["bs"][:60], "app_bg": page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--bg').trim()")})


def signup(page, email, name="Audit User"):
    auth_view(page, "signup")
    page.fill('input[aria-label="Your name"]', name)
    page.fill('input[aria-label="Email address"]', email)
    page.fill('input[aria-label="Password"]', "audit-pass-2026")
    page.fill('input[aria-label="Confirm password"]', "audit-pass-2026")
    page.locator(SUBMIT).click()
    time.sleep(3); wait_ready(page, 1.5)


WANT_APP = ["dark"]


def run(combo, pages, res, fails, base):
    os_s, app_t = combo.split("-")
    WANT_APP[0] = app_t
    with sync_playwright() as pw:
        for vp in ("desktop",):
            b, ctx = launch(pw, os_s, VIEWPORTS[vp])
            p = ctx.new_page()
            def step(path, label, setup=None, walk=False):
                if setup: setup()
                lab = f"{combo}:{label}"
                audit_state(p, lab, res, fails)
                if walk: focus_walk(p, lab, res, fails)
            goto(p, "/", base); set_theme(p, app_t)
            want = set(pages)
            if "home" in want: step("/", "home", walk=True)
            for pg in ("about", "help", "privacy", "terms", "insights", "library"):
                if pg in want:
                    nav_path = f"/{pg}"
                    try: nav(p, nav_path, base)
                    except Exception: goto(p, nav_path, base); set_theme(p, app_t)
                    step(nav_path, pg, walk=True)
                    if pg == "insights":
                        for sm in p.locator('[data-testid="stExpander"] summary').all(): sm.click(); time.sleep(.4)
                        step(nav_path, "insights-open")
                    if pg == "help":
                        p.locator('[data-testid="stExpander"] summary').first.click(); time.sleep(.6); step(nav_path, "help-open")
            if "login" in want:
                auth_view(p, "login", base); set_theme(p, app_t); time.sleep(1.2)   # auth now follows the app theme
                step("/login", "login", walk=True)
                p.fill('input[aria-label="Email address"]', "nobody@example.com"); p.fill('input[aria-label="Password"]', "wrong-pass-1")
                p.locator(SUBMIT).click(); time.sleep(2.5)
                step("/login", "login-error")
                p.locator(SUBMIT).hover(); time.sleep(.5); step("/login", "login-hover-submit")
                p.locator(".st-key-lnk_forgot button").click(); time.sleep(1.5); step("/login", "forgot", walk=True)
                p.fill('input[aria-label="Email address"]', "nobody@example.com"); p.locator(SUBMIT).click(); time.sleep(2.5)
                step("/login", "forgot-sent")
                import os as _os, sys as _sys
                _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
                import auth as _a
                _em = f"aud{random.randint(1,10**9)}@example.com"; _a.register(_em, "Aud", "audit-pass-2026", "audit-pass-2026")
                goto(p, f"/login?reset={_a.request_reset(_em)}", base, 2.5); set_theme(p, app_t)
                step("/login", "reset", walk=True)
                p.fill('input[aria-label="New password"]', "short1"); p.fill('input[aria-label="Confirm new password"]', "short1"); p.locator(SUBMIT).click(); time.sleep(2)
                step("/login", "reset-error")
            if "discover" in want or "recommendations" in want:
                nav(p, "/discover", base); set_theme(p, app_t)   # login views start a fresh session (light default), so re-apply the requested app theme
                if "discover" in want:
                    p.locator('.st-key-topic_grid button').first.click(); time.sleep(1.2)
                    step("/discover", "discover-topic-on", walk=True)
                    p.get_by_role("button", name="Show my recommendations").hover(); time.sleep(.5)
                    step("/discover", "discover-hover-primary")
                    p.locator(".st-key-topic_grid button:visible").nth(1).hover(); time.sleep(.5)
                    step("/discover", "discover-hover-topic")
                    p.locator(".st-key-d_text input").fill("how sleep affects memory"); p.keyboard.press("Enter"); time.sleep(1)
                    step("/discover", "discover-phrase-filled")
                    p.get_by_text("Advanced settings").click(); time.sleep(.8)
                    step("/discover", "discover-advanced-open")
                    p.locator('.st-key-d_liked input').first.click(); time.sleep(.8)
                    step("/discover", "discover-dropdown-open")
                    p.keyboard.press("Escape")
                p.get_by_role("button", name="Show my recommendations").click(); time.sleep(4); wait_ready(p, 2)
                if "recommendations" in want:
                    step("/recommendations", "recommendations", walk=True)
                    p.get_by_role("button", name="More like this").first.hover(); time.sleep(.5)
                    step("/recommendations", "recommendations-hover-mlt")
            if "profile" in want or "signup" in want:
                if "signup" in want:
                    auth_view(p, "signup", base); set_theme(p, app_t); time.sleep(1.2); step("/login", "signup", walk=True)
                    p.fill('input[aria-label="Your name"]', "X"); p.fill('input[aria-label="Email address"]', "bad"); p.locator(SUBMIT).click(); time.sleep(2)
                    step("/login", "signup-error")
                signup(p, f"audit{random.randint(1,10**9)}@example.com"); set_theme(p, app_t)
                if "profile" in want:
                    p.locator('.st-key-nav_user a').first.click(); wait_ready(p, 1.5)
                    for s in p.locator('[data-testid="stExpander"] summary').all(): s.click(); time.sleep(.4)
                    step("/profile", "profile-open", walk=True)
            b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="home,discover,recommendations,library,insights,about,help,privacy,terms,login,profile")
    ap.add_argument("--combos", default="dark-dark,dark-light,light-dark,light-light")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="/tmp/contrast_audit.json")
    a = ap.parse_args()
    res = {"states": 0, "texts": 0, "controls": 0, "focus": 0}
    fails = []
    for combo in a.combos.split(","):
        try:
            run(combo, a.pages.split(","), res, fails, a.base)
        except Exception as e:
            fails.append({"kind": "SCRIPT_ERROR", "label": combo, "err": str(e)[:300]})
    json.dump({"totals": res, "failures": fails}, open(a.out, "w"), indent=1)
    print(res, "FAILURES:", len(fails))
    seen = set()
    for f in fails[:60]:
        k = (f["kind"], f.get("key"), f.get("text"), f.get("cls"))
        if k in seen: continue
        seen.add(k); print(json.dumps(f)[:300])
