"""Shared UI components: shell, navigation, footer, cards, charts. All markup uses theme tokens only."""
from __future__ import annotations

import html
import inspect
from typing import Dict, Iterable, List, Optional

import streamlit as st

import config
import theme

PAGE_OBJS: Dict[str, str] = {k: path for k, path, _ in config.PAGES}   # script paths relative to the entry point


_H = "horizontal" in inspect.signature(st.container).parameters


def hcontainer(key: str):
    """Horizontal flex container where supported; plain keyed container otherwise (CSS lays it out as a row)."""
    return st.container(key=key, horizontal=True) if _H else st.container(key=key)


def esc(s) -> str:
    return html.escape(str(s), quote=True)


# ---------- shell ----------
_JS = {"unsafe_allow_javascript": True} if "unsafe_allow_javascript" in inspect.signature(st.html).parameters else {}

# One shared manager: lazy-loads a clip only when it nears the viewport, plays it while visible, pauses it when off-screen,
# never plays under reduced motion, and keeps the (otherwise hidden) scroll container out of the tab order.
MEDIA_JS = """<script>(function(){
function fixMain(){var m=document.querySelector('[data-testid="stMain"]');if(m&&m.getAttribute('tabindex')!=='-1')m.setAttribute('tabindex','-1');}
if(window.__curio){window.__curio.scan();fixMain();return;}
var rm=window.matchMedia('(prefers-reduced-motion: reduce)');
var io=new IntersectionObserver(function(es){es.forEach(function(e){var v=e.target;
  if(e.isIntersecting){if(rm.matches)return;
    if(!v.getAttribute('src')&&v.dataset.src){v.setAttribute('src',v.dataset.src);v.load();}
    var p=v.play();if(p&&p.catch)p.catch(function(){});}
  else{try{v.pause();}catch(x){}}});},{rootMargin:'120px 0px',threshold:0.01});
function scan(){document.querySelectorAll('video[data-curio]').forEach(function(v){if(!v.__o){v.__o=1;v.muted=true;io.observe(v);}});fixMain();}
new MutationObserver(scan).observe(document.body,{childList:true,subtree:true});
window.__curio={scan:scan};scan();})();</script>"""


def inject_theme(force: str | None = None) -> str:
    """Inject the theme CSS. `force` can pin a palette for a page (no page uses it now) without
    touching the visitor's saved theme choice, so every other page still follows their setting."""
    import session
    session.revalidate()
    t = force if force in ("light", "dark") else theme.initial_theme()
    if force:
        theme.initial_theme()   # still initialise the stored preference
    st.html(theme.build_css(t) + MEDIA_JS, **_JS)
    session.cookie_script()
    return t


def _links(keys: Iterable[str]) -> None:
    labels = {k: lbl for k, _, lbl in config.PAGES}
    for k in keys:
        st.page_link(PAGE_OBJS[k], label=labels[k])


def topbar() -> None:
    t = st.session_state.get("theme", theme.DEFAULT_THEME)
    with hcontainer("topbar"):
        with st.container(key="brand"):
            st.page_link(PAGE_OBJS["home"], label=config.APP_NAME)
        with hcontainer("nav_links"):
            _links(config.NAV_KEYS[1:])
        with hcontainer("tools"):
            import session
            u = session.current_user()
            if u:
                with st.container(key="nav_user"):
                    st.page_link(PAGE_OBJS["profile"], label=u["name"].split()[0][:14])
            else:
                with st.container(key="nav_login"):
                    st.page_link(PAGE_OBJS["login"], label="Log in")
            st.button("Light" if t == "dark" else "Dark", key="theme_toggle", on_click=theme.toggle_theme,
                      help="Switch between the light and dark palettes")
            with st.container(key="nav_menu"):
                with st.popover("Menu"):
                    with st.container(key="nav_menu_body"):
                        _links(config.NAV_KEYS)
                        _links(["profile"] if u else ["login"])


def static_notice() -> None:
    """Fonts and the hero video are served via Streamlit static serving, which is read from the *launch* directory's config."""
    try:
        enabled = bool(st.get_option("server.enableStaticServing"))
    except Exception:
        enabled = True
    if not enabled:
        st.html('<div class="callout" role="status"><b>Static files are switched off.</b> Fonts and the homepage video need '
                'static serving. Start the app with run_windows.bat, or add <code>--server.enableStaticServing true</code> to the streamlit command.</div>')


def begin() -> None:
    inject_theme()
    topbar()
    static_notice()


def stage(video: str, tone: str = "dark", cls: str = "") -> str:
    """A background clip. The poster is a CSS background so something shows before (or instead of) the clip: slow networks,
    blocked autoplay and prefers-reduced-motion all fall back to the poster. The clip's src is only set when it scrolls near."""
    u = f"{config.STATIC_URL}/video/{video}"
    return (f'<div class="stage {cls}" data-tone="{tone}" style="background-image:url({u}.jpg)" aria-hidden="true">'
            f'<video data-curio="1" data-src="{u}.mp4" muted loop playsinline preload="none" tabindex="-1"></video>'
            f'<div class="scrim scrim-{tone}"></div></div>')


def _nav_active(key: str) -> None:
    if key in config.NAV_KEYS:
        k = key
        sel = lambda root: f'{root} a[href="{k}"],{root} a[href$="/{k}"]'
        st.html(f'<style>{sel(".st-key-nav_links")},{sel(".st-key-nav_menu_body")}{{color:var(--ink)!important;background:var(--wash-2)!important;'
                f'box-shadow:inset 0 -2px 0 var(--emph)}}{sel(".st-key-vhead .st-key-nav_links")}{{color:var(--g)!important;background:rgba(var(--gr),.16)!important;'
                f'box-shadow:inset 0 -2px 0 var(--g)}}</style>')


def page_open(key: str, eyebrow: str, title_html: str, lede: str = "") -> None:
    """Video header (the page's own clip) with navigation over it, then the constrained body column."""
    inject_theme()
    video = config.PAGE_VIDEO.get(key, "islands")
    tone = config.VIDEOS[video]
    with st.container(key="vhead"):
        st.html(stage(video, tone, "stage-head"))
        topbar()
        lede_html = f'<p class="lede">{lede}</p>' if lede else ""
        st.html(f'<header class="page-head"><div class="eyebrow">{esc(eyebrow)}</div><h1 class="display">{title_html}</h1>{lede_html}</header>')
    _nav_active(key)
    open_body()
    static_notice()


def open_body() -> None:
    st.container(key="body").__enter__()


def vband(key: str, title_html: str, sub: str = "") -> None:
    """A lazy video band between solid editorial sections."""
    video = config.BAND_VIDEO.get(key, "moss")
    tone = config.VIDEOS[video]
    st.html(f'<section class="vband">{stage(video, tone, "stage-band")}<div class="vband-copy"><h2 class="h2">{title_html}</h2>'
            f'{f"<p>{esc(sub)}</p>" if sub else ""}</div></section>')


def scroll_top_if_requested() -> None:
    n = st.session_state.pop("scroll_top", 0)
    if n:
        st.html(f"""<script>/*{n}*/(function(){{function go(){{var m=document.querySelector('[data-testid="stMain"]');
if(m)m.scrollTo(0,0);window.scrollTo(0,0);}}[0,120,400,900].forEach(function(t){{setTimeout(go,t)}});}})();</script>""", **_JS)


def request_scroll_top() -> None:
    st.session_state["scroll_top"] = st.session_state.get("scroll_top", 0) + 1


def footer() -> None:
    with st.container(key="footer"):
        st.html(f"""<div class="foot-grid"><div><div class="foot-brand">{config.APP_NAME}</div>
<p class="foot-note">A content-based TED Talks discovery engine built on TF-IDF over transcripts and topic tags.
Independent academic project; not affiliated with or endorsed by TED Conferences, LLC.
Talk titles, descriptions and links belong to TED.</p></div></div>""")
        with hcontainer("footer_links"):
            _links(["discover", "library", "insights", "about", "help", "privacy", "terms", "login"])


def page_head(eyebrow: str, title_html: str, lede: str = "") -> None:
    lede_html = f'<p class="lede">{lede}</p>' if lede else ""
    st.html(f'<header class="page-head"><div class="eyebrow">{esc(eyebrow)}</div><h1 class="display">{title_html}</h1>{lede_html}</header>')


# ---------- fragments ----------
def chips(tags: List[str], hits: Optional[List[str]] = None, limit: int = 6) -> str:
    hits_l = {h.lower() for h in (hits or [])}
    ordered = sorted(tags, key=lambda x: (x.lower() not in hits_l))[:limit]
    return '<div class="chips">' + "".join(
        f'<span class="chip{" hit" if x.lower() in hits_l else ""}">{esc(x)}</span>' for x in ordered) + "</div>"


def _fmt_views(n: int) -> str:
    return f"{n/1e6:.1f}M" if n >= 1e6 else (f"{n/1e3:.0f}K" if n >= 1e3 else str(n))


def meta_line(r) -> str:
    return (f'<div class="meta"><span>{_fmt_views(r["views"])} views</span><span>{r["duration_min"]:.0f} min</span>'
            f'<span>{r["year"]}</span><span>{esc(r["event"])}</span></div>')


def ted_link(url: str, label: str = "Watch on TED") -> str:
    return f'<a class="link-ted" href="{esc(url)}" target="_blank" rel="noopener noreferrer">{label}<span aria-hidden="true">\u2197</span></a>'


def keywords(r) -> str:
    """Highlighted shared transcript terms (exact top contributors to the cosine score) when available."""
    terms = r.get("shared_terms") if hasattr(r, "get") else None
    if terms is None or len(terms) == 0:
        return ""
    marks = "".join(f'<mark class="kw">{esc(t)}</mark>' for t in terms)
    return f'<div class="kwline"><span class="kwlab">Shared language</span>{marks}</div>'


def feature_card(r, score_caption: str) -> str:
    return f"""<article class="feature" aria-label="Top recommendation">
<div class="feature-top"><div class="feature-rank" aria-hidden="true">01</div>
<div class="score-block"><div class="score-val">{r['score']:.3f}</div><div class="score-cap">{esc(score_caption)}</div><div class="score-cap" style="text-transform:none;letter-spacing:.02em">similarity, not a probability</div></div></div>
<div class="eyebrow">Your best match</div>
<h2 class="feature-title">{esc(r['title'])}</h2><div class="feature-speaker">{esc(r['speaker'])}</div>
<p class="feature-desc">{esc(r['description'])}</p>
{chips(r['tags'], r['shared_tags'], 8)}
<div class="why"><b>Why this talk</b>{esc(r['explanation'])}</div>{keywords(r)}
{meta_line(r)}{ted_link(r['url'])}</article>"""


def row_card(r, max_score: float) -> str:
    pct = 0 if max_score <= 0 else min(100, 100 * r["score"] / max_score)
    return f"""<article class="row-card"><div class="row-rank" aria-hidden="true">{r['rank']:02d}</div>
<div><h3 class="row-title">{esc(r['title'])}</h3><div class="row-speaker">{esc(r['speaker'])}</div>
<p class="row-desc">{esc(r['description'])}</p>{chips(r['tags'], r['shared_tags'], 5)}
<div class="why"><b>Why this talk</b>{esc(r['explanation'])}</div>{keywords(r)}{meta_line(r)}{ted_link(r['url'])}</div>
<div class="row-score"><div class="score-val" style="font-size:1.35rem">{r['score']:.3f}</div>
<div class="bar" role="img" aria-label="Score relative to top match {pct:.0f} percent"><i style="width:{pct:.0f}%"></i></div></div></article>"""


def table(headers: List[str], rows: List[List[str]], num_cols: Iterable[int] = (), best_row: Optional[int] = None) -> str:
    nc = set(num_cols)
    th = "".join(f'<th class="{"num" if i in nc else ""}" scope="col">{h}</th>' for i, h in enumerate(headers))
    body = ""
    for ri, row in enumerate(rows):
        cls = ' class="best"' if best_row == ri else ""
        body += f"<tr{cls}>" + "".join(f'<td class="{"num" if i in nc else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def hbar_chart(title: str, sub: str, items: List[tuple], vmax: Optional[float] = None, best_label: Optional[str] = None) -> str:
    """items: [(label, value)]; sorted desc by caller. Bars use palette tokens only."""
    vmax = vmax or max(v for _, v in items) or 1.0
    rows = ""
    cols = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)"]
    for i, (lab, v) in enumerate(items):
        w = max(0.5, 100 * v / vmax)
        top = " top" if lab == best_label else ""
        rows += (f'<div class="hb{top}"><div class="lab">{esc(lab)}</div><div class="trk" aria-hidden="true">'
                 f'<i style="width:{w:.1f}%;background:{cols[min(i, 4)]}"></i></div><div class="v">{v:.3f}</div></div>')
    return f'<section class="chart" aria-label="{esc(title)}"><h5>{esc(title)}<span>{esc(sub)}</span></h5>{rows}</section>'


# ---------- states: errors, diagnostics, safe backend access ----------
def error_state(title_html: str, message: str, hint: str = "") -> None:
    hint_html = f'<p class="legend-note" style="margin-top:1rem">{esc(hint)}</p>' if hint else ""
    st.html(f'<div class="empty" role="alert"><div class="h2">{title_html}</div><p>{esc(message)}</p>{hint_html}</div>')


def diagnostics(problems: List[str]) -> None:
    """Shown instead of a redacted Streamlit error when the environment is not ready."""
    inject_theme()
    items = "".join(f"<li>{esc(p)}</li>" for p in problems)
    st.html(f"""<header class="page-head"><div class="eyebrow">Setup check</div>
<h1 class="display">Almost there.<br><em>One thing</em> to fix.</h1>
<p class="lede">CURIO could not start because the environment is not complete. Nothing has been changed or guessed.</p></header>
<div class="callout"><ul style="margin:0;padding-left:1.1rem">{items}</ul></div>""")


def get_store_or_stop():
    import data_access as da
    try:
        with st.spinner("Loading the talk catalogue and models"):
            return da.get_store()
    except da.BackendError as exc:
        error_state("The models could not be <em>loaded</em>", str(exc), "Fix the file above, then reload this page.")
        footer()
        st.stop()


def get_eval_or_stop():
    import data_access as da
    try:
        return da.get_eval()
    except da.BackendError as exc:
        error_state("The evaluation results could not be <em>read</em>", str(exc))
        footer()
        st.stop()


def talk_actions(talk_id: int, where: str, similar_cb=None) -> None:
    """Save and More-like-this buttons for one talk. `where` keeps widget keys unique per page."""
    import session
    import flows
    saved = int(talk_id) in session.saved_ids()
    with hcontainer(f"act_{where}_{talk_id}"):
        if similar_cb is not None:
            st.button("More like this", key=f"ml_{where}_{talk_id}", on_click=similar_cb, args=(int(talk_id),))
        st.button("Saved ✓" if saved else "Save talk", key=f"sv_{where}_{talk_id}", on_click=_save_cb, args=(int(talk_id),))   # no tooltip argument: the popup sits over the focus ring and fails the contrast audit


def _save_cb(talk_id: int) -> None:
    import session
    if not session.toggle_save(talk_id):
        st.session_state["need_login"] = True
