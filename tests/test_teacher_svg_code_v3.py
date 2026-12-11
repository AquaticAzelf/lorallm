"""Tests for teacher_svg_pilot + teacher_code_v3 (pure verifiers/refs)."""

from scripts import teacher_code_v3 as C3
from scripts import teacher_svg_pilot as TS


def test_svg_verify_shapes_accepts_and_rejects():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
           '<circle cx="200" cy="150" r="28" fill="red"/></svg>')
    specs = [{"shape": "circle", "color": "red", "pos": "center", "x": 200, "y": 150}]
    assert TS.verify_shapes(svg, specs)
    wrong_color = svg.replace("red", "blue")
    assert not TS.verify_shapes(wrong_color, specs)
    wrong_pos = svg.replace('cx="200"', 'cx="60"')
    assert not TS.verify_shapes(wrong_pos, specs)


def test_svg_verify_chart_proportions():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
           '<rect x="40" y="80" width="48" height="180" fill="steelblue"/>'
           '<rect x="120" y="170" width="48" height="90" fill="steelblue"/>'
           '<text x="64" y="282">Apples</text><text x="144" y="282">Pears</text></svg>')
    assert TS.verify_chart(svg, {"Apples": 20, "Pears": 10})
    assert not TS.verify_chart(svg, {"Apples": 20, "Pears": 15})


def test_code_v3_references_handchecked():
    assert C3._bfs_levels({"A": ["B", "C"], "B": ["D"], "C": [], "D": []}, "A") == \
        {"A": 0, "B": 1, "C": 1, "D": 2}
    assert C3._topo_ref({"B": ["C"], "A": ["C"], "C": []}) == ["A", "B", "C"]
    assert C3._merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]
    assert C3._bisect_left_ref([1, 3, 3, 5], 3) == 1
    assert C3._lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4


def test_code_v3_check_allows_collections_rejects_os():
    code = ("from collections import deque\n"
            "def bfs_levels(graph, start):\n"
            "    levels = {start: 0}\n"
            "    q = deque([start])\n"
            "    while q:\n"
            "        node = q.popleft()\n"
            "        for nb in graph.get(node, []):\n"
            "            if nb not in levels:\n"
            "                levels[nb] = levels[node] + 1\n"
            "                q.append(nb)\n"
            "    return levels")
    tests = [(({"A": ["B"], "B": []}, "A"), {"A": 0, "B": 1})]
    ok, reason = C3.check_code_v3(code, "bfs_levels", tests)
    assert ok, reason
    bad = "import os\n" + code
    ok, reason = C3.check_code_v3(bad, "bfs_levels", tests)
    assert not ok and reason == "disallowed import"
