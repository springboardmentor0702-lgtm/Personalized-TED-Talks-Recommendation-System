"""Regression tests for defects found in the controlled-improvement pass."""
import re
from pathlib import Path

CSS = (Path(__file__).resolve().parent.parent / "styles" / "curio.css").read_text(encoding="utf-8")


def _rule(selector_start):
    for line in CSS.splitlines():
        if line.startswith(selector_start):
            return line
    raise AssertionError(selector_start)


def test_auth_input_fill_is_opaque_enough_over_the_bright_video_shaft():
    # Found by the pixel audit: reset-error field edge measured 1.36-1.73:1 where the doorway video is brightest.
    line = _rule('.st-key-auth_card [data-testid="stTextInputRootElement"]{')
    alpha = float(re.search(r"background:rgba\(4,1,9,([.\d]+)\)", line).group(1))
    assert alpha >= 0.9
    assert "box-shadow:0 0 0 1px rgba(4,1,9," in line   # dark outer edge so the pale border never sits on pale video


def test_auth_input_uses_only_palette_colours():
    line = _rule('.st-key-auth_card [data-testid="stTextInputRootElement"]{')
    assert not re.findall(r"#[0-9a-fA-F]{3,6}", line)


def test_audit_reapplies_app_theme_after_fresh_session():
    src = (Path(__file__).resolve().parent.parent / "scripts" / "contrast_audit.py").read_text(encoding="utf-8")
    assert 'nav(p, "/discover", base); set_theme(p, app_t)' in src


def test_save_button_has_no_tooltip_popup_over_its_focus_ring():
    src = (Path(__file__).resolve().parent.parent / "components.py").read_text(encoding="utf-8")
    block = src[src.index('st.button("Saved'):]
    block = block[: block.index("\n\n")]
    assert "help=" not in block


def test_auth_input_border_is_fully_opaque():
    # With a translucent border, the edge-vs-fill contrast pair could both fall under 3:1 on mid-bright video frames.
    line = _rule('.st-key-auth_card [data-testid="stTextInputRootElement"]{')
    assert "border:1px solid rgb(var(--gr))" in line
