"""Tests for svg_v2_pilot + threejs_v2_pilot generators."""

import re
import xml.etree.ElementTree as ET

from scripts import svg_v2_pilot as S2
from scripts import threejs_v2_pilot as T2
from scripts.threejs_pilot import check_js_syntax
from scripts.validate_v8 import parse_messages


def _extract(row, fence):
    body = parse_messages(row["text"])[-1][1]
    return re.search(rf"```{fence}\n(.*?)```", body, re.S).group(1)


def test_svg_v2_rows_parse():
    rows = S2.make_rows(seed=18)
    assert len(rows) == 150
    for row in rows:
        ET.fromstring(_extract(row, "svg"))


def test_svg_v2_pie_paths_match_legend():
    rows = S2.make_rows(seed=18)
    pies = [r for r in rows if "pie chart" in parse_messages(r["text"])[0][1]]
    assert pies
    for row in pies:
        prompt = parse_messages(row["text"])[0][1]
        data = dict(re.findall(r"([A-Z][a-z]+)=(\d+)", prompt))
        root = ET.fromstring(_extract(row, "svg"))
        paths = [e for e in root.iter() if e.tag.endswith("path")]
        assert len(paths) == len(data)


def test_svg_v2_scatter_points_match_prompt():
    rows = S2.make_rows(seed=18)
    scatters = [r for r in rows if "scatter plot" in parse_messages(r["text"])[0][1]]
    assert scatters
    for row in scatters[:10]:
        prompt = parse_messages(row["text"])[0][1]
        points = re.findall(r"\((\d+), (\d+)\)", prompt)
        root = ET.fromstring(_extract(row, "svg"))
        circles = [e for e in root.iter() if e.tag.endswith("circle")]
        assert len(circles) == len(points)
        cxs = [float(c.get("cx")) for c in circles]
        assert min(cxs) == 60.0 and max(cxs) == 360.0


def test_threejs_v2_rows_syntax():
    rows = T2.make_rows(seed=19)
    assert len(rows) == 45
    for row in rows[:10]:
        assert check_js_syntax(_extract(row, "javascript"))


def test_threejs_v2_solar_planet_entries():
    rows = T2.make_rows(seed=19)
    solar = [r for r in rows if "solar system" in parse_messages(r["text"])[0][1]]
    assert solar
    for row in solar:
        prompt = parse_messages(row["text"])[0][1]
        n = int(re.search(r"and (\d+) planets", prompt).group(1))
        code = _extract(row, "javascript")
        assert code.count("radius:") == n
        assert "orbitGroups" in code
