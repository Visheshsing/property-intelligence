"""Hand-drawn SVG artwork for the home page: no image files, scales cleanly, and changes colour by seed."""
PALETTES = [("#4F46E5", "#A5B4FC"), ("#7C3AED", "#C4B5FD"), ("#0EA5E9", "#BAE6FD"), ("#059669", "#A7F3D0"),
            ("#D97706", "#FDE68A"), ("#DB2777", "#FBCFE8")]


def _frame(body: str, sky: str, w: int = 320, h: int = 190) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;display:block">'
            f'<rect width="{w}" height="{h}" fill="{sky}"/><circle cx="{w - 50}" cy="40" r="20" fill="#FEF3C7"/>{body}</svg>')


def _flat(main: str, light: str) -> str:
    windows = "".join(f'<rect x="{x}" y="{y}" width="14" height="16" rx="2" fill="{light}"/>'
                      for x in (108, 136, 164, 192) for y in (52, 80, 108))
    return (f'<rect x="92" y="34" width="132" height="120" rx="6" fill="{main}"/>{windows}'
            f'<rect x="143" y="128" width="30" height="26" rx="3" fill="{light}"/>'
            f'<rect x="40" y="70" width="48" height="84" rx="5" fill="{main}" opacity=".7"/>'
            f'<rect x="232" y="84" width="46" height="70" rx="5" fill="{main}" opacity=".7"/>'
            f'<rect y="154" width="320" height="36" fill="#86EFAC"/>')


def _house(main: str, light: str) -> str:
    return (f'<rect y="150" width="320" height="40" fill="#86EFAC"/><rect x="95" y="84" width="130" height="68" fill="{light}"/>'
            f'<polygon points="82,88 160,32 238,88" fill="{main}"/><rect x="146" y="112" width="28" height="40" rx="3" fill="{main}"/>'
            f'<rect x="106" y="100" width="26" height="22" rx="2" fill="#FFFFFF"/><rect x="188" y="100" width="26" height="22" rx="2" fill="#FFFFFF"/>'
            f'<rect x="206" y="40" width="14" height="30" fill="{main}"/>')


def _plot(main: str, light: str) -> str:
    posts = "".join(f'<rect x="{x}" y="112" width="6" height="40" fill="{main}"/>' for x in range(50, 280, 38))
    return (f'<rect y="120" width="320" height="70" fill="#86EFAC"/><polygon points="40,150 280,150 250,128 70,128" fill="{light}"/>'
            f'{posts}<rect x="50" y="122" width="232" height="5" fill="{main}"/><rect x="50" y="138" width="232" height="5" fill="{main}"/>'
            f'<polygon points="150,96 160,70 170,96" fill="#059669"/><rect x="157" y="96" width="6" height="16" fill="#92400E"/>')


_DRAW = {"flat": _flat, "house": _house, "plot": _plot}


def property_art(kind: str, seed: int = 0) -> str:
    main, light = PALETTES[seed % len(PALETTES)]
    return _frame(_DRAW.get(kind, _house)(main, light), "#EEF2FF")


def hero_art() -> str:
    skyline = "".join(f'<rect x="{x}" y="{150 - h}" width="34" height="{h}" rx="4" fill="#FFFFFF" opacity="{o}"/>'
                      for x, h, o in [(20, 70, .55), (64, 110, .8), (108, 85, .65), (152, 130, .9), (196, 95, .7), (240, 120, .85), (284, 75, .6)])
    windows = "".join(f'<rect x="{x}" y="{y}" width="8" height="10" rx="1" fill="#C7D2FE"/>'
                      for x in (72, 160, 248) for y in (36, 58, 80, 102))
    return ('<svg viewBox="0 0 330 160" xmlns="http://www.w3.org/2000/svg" role="img" style="width:100%;height:auto;display:block">'
            f'{skyline}{windows}<rect y="150" width="330" height="10" fill="#FFFFFF" opacity=".5"/></svg>')
