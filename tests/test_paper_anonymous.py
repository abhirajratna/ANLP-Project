"""The version of the paper for double-blind review names nobody and links to nothing of ours."""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
OURS = re.compile(r"abhiraj|ayush|ojas|kataria|parth|duckduck|goose|iiit|anlp|frenchknuckles|viva-slides|\bada\b", re.I)


def printed(tex: str) -> str:
    """``tex`` as the anonymous build prints it: without comments and without the branches for the named version."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    return re.sub(r"\\ifdefined\\Anonymous(.*?)(?:\\else(.*?))?\\fi\b", lambda m: m.group(1), tex, flags=re.S)


def test_the_anonymous_build_hides_the_authors():
    entry = printed((PAPER / "anonymous.tex").read_text(encoding="utf-8"))
    assert entry.index(r"\def\Anonymous{}") < entry.index(r"\input{main}")
    main = printed((PAPER / "main.tex").read_text(encoding="utf-8"))
    assert r"\usepackage[review]{acl}" in main and r"\usepackage{acl}" not in main
    # in review mode acl.sty prints 'Anonymous' in place of \author; nothing else may name us
    assert r"\ifacl@anonymize" in (PAPER / "acl.sty").read_text(encoding="utf-8")
    body = re.sub(r"\\author\{.*?\}\n", "", main, flags=re.S)
    body = re.sub(r"\\(input|graphicspath|IfFileExists)\{.*", "", body)
    assert not OURS.search(body), OURS.search(body)


def test_no_section_names_us():
    for f in [*PAPER.glob("sections/*.tex"), *PAPER.glob("tables/**/*.tex")]:
        text = re.sub(r"\\(input|includegraphics|IfFileExists)\b.*", "", printed(f.read_text(encoding="utf-8")))
        hit = OURS.search(text)
        assert not hit, f"{f.name}: {text[max(0, hit.start() - 40):hit.end() + 40]!r}"
