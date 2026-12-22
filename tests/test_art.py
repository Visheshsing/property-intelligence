from streamlit_app.art import hero_art, property_art


def test_art_is_valid_looking_svg_and_deterministic():
    for kind in ("flat", "house", "plot"):
        svg = property_art(kind, seed=3)
        assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
        assert svg == property_art(kind, seed=3)
    assert property_art("flat", 1) != property_art("flat", 2)  # palette varies by seed
    assert hero_art().startswith("<svg")


def test_unknown_kind_falls_back_instead_of_failing():
    assert property_art("castle", 1).startswith("<svg")
