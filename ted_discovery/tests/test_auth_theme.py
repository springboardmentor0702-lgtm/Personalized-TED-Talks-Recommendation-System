"""Authentication follows the app theme (light = pale glass, dark = cinematic dark glass); inputs/autofill are themed."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIGHT = (ROOT / "styles" / "auth_light.css").read_text(encoding="utf-8")
MAIN = (ROOT / "styles" / "curio.css").read_text(encoding="utf-8")
LOGIN = (ROOT / "pages" / "login.py").read_text(encoding="utf-8")
PALETTE = {"#181320", "#f9f6fe", "#5a3e89", "#86266b", "#933f65", "#e3deeb", "#040109", "#291055", "#560b41", "#681238"}
RGB_OK = {"24,19,32", "249,246,254", "90,62,137", "134,38,107", "147,63,101", "227,222,235", "4,1,9", "41,16,85", "86,11,65", "104,18,56"}


def test_login_page_is_not_pinned_to_a_palette():
    assert 'inject_theme("dark")' not in LOGIN and "inject_theme('dark')" not in LOGIN
    assert "auth_light.css" in LOGIN and '_THEME == "light"' in LOGIN


def test_light_sheet_uses_only_palette_colours():
    hexes = {h.lower() for h in re.findall(r"#[0-9a-fA-F]{6}\b", LIGHT)}
    assert hexes <= PALETTE, hexes - PALETTE
    for r, g, b in re.findall(r"rgba?\((\d+),\s*(\d+),\s*(\d+)", LIGHT):
        assert f"{r},{g},{b}" in RGB_OK, (r, g, b)


def test_light_sheet_is_scoped_to_the_auth_page():
    css = re.sub(r"/\*.*?\*/", "", LIGHT, flags=re.S)
    for sel in re.findall(r"(?m)^([^{}/@\s][^{]*)\{", css):
        for part in sel.split(","):
            assert ".st-key-auth_card" in part, part.strip()


def test_autofill_is_themed_in_both_sheets():
    assert ":-webkit-autofill" in LIGHT and "#f9f6fe inset" in LIGHT and "-webkit-text-fill-color:#181320" in LIGHT
    assert ":-webkit-autofill" in MAIN and "#040109 inset" in MAIN and "-webkit-text-fill-color:#e3deeb" in MAIN


def test_light_inputs_are_paper_not_white_or_blue():
    assert "rgba(249,246,254,.96)" in LIGHT   # the palette paper, 96% opaque
    assert not re.search(r"#fff\b|#ffffff|#e8f0fe|rgb\(255,\s*255,\s*255\)", LIGHT, re.I)


def test_light_surface_differs_from_dark():
    assert "rgba(249,246,254,.8)" in LIGHT and "rgba(4,1,9,.58)" in MAIN
