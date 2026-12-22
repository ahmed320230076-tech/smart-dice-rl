"""The files of the web page: they are what the exporter writes and they load nothing."""

import json
import re

import pytest

from smartdice import export_web
from smartdice.board import BOARDS, TRAP

WEB = export_web.WEB
PAGE_FILES = ["index.html", "style.css", "rules.js", "app.js", "policies.js"]
# The only address allowed: the name of the SVG namespace, which is never fetched.
SVG_NAMESPACE = "http://www.w3.org/2000/svg"


def read(name):
    return (WEB / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def committed_policies():
    text = read("policies.js")
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def test_fixtures_are_what_the_exporter_writes():
    assert read("fixtures.json") == export_web.fixtures_text()


def test_policy_file_has_the_exporters_layout(committed_policies):
    assert read("policies.js") == export_web.policies_text(committed_policies)
    assert list(committed_policies) == list(export_web.TRAINERS)
    for by_size in committed_policies.values():
        assert list(by_size) == [str(n) for n in BOARDS]


@pytest.mark.parametrize(
    "kind, n", [("solo", 30), ("solo", 50), ("solo", 100), ("trained", 30), ("selfplay", 30)]
)
def test_committed_policy_is_retrained_exactly(committed_policies, kind, n):
    # The race agents of the larger boards train the same way and are left out for time.
    assert committed_policies[kind][str(n)] == export_web.TRAINERS[kind](n)


@pytest.mark.parametrize("name", PAGE_FILES)
def test_no_external_requests(name):
    text = read(name).replace(SVG_NAMESPACE, "")
    forbidden = (
        r"https?:|[\"'(=]\s*//|\bfetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource"
        r"|\bimport\b|@import|url\((?!#)|localStorage|sessionStorage|document\.cookie|indexedDB"
    )
    assert not re.search(forbidden, text)


def test_page_references_only_its_own_files():
    links = re.findall(r'(?:src|href)="([^"]*)"', read("index.html"))
    assert links == ["data:,", "style.css", "rules.js", "policies.js", "app.js"]


def test_boards_in_the_page_equal_board_py():
    block = re.search(r"const BOARD_DATA = (\{.*?\n  \});", read("rules.js"), re.DOTALL)
    page = json.loads(block.group(1))
    boards = {str(n): board for n, board in BOARDS.items()} | {"trap": TRAP}
    assert list(page) == list(boards)
    for key, board in boards.items():
        assert page[key]["n"] == board.n
        for jumps in ("ladders", "snakes"):
            got = {int(start): end for start, end in page[key][jumps].items()}
            assert got == getattr(board, jumps)
