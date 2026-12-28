"""Check public API coverage and local links in a fresh MkDocs build."""

import ast
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
BASE = "https://kye9216789.github.io/rtgeomdl/"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.anchors = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.anchors.add(value)
            elif key in {"href", "src"} and value:
                self.links.append(value)


def public_names():
    source = ROOT / "python"
    for path in (source / "rtgeomdl").rglob("*.py"):
        parts = path.relative_to(source).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if any(part.startswith("_") for part in module.split(".")):
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            ):
                for name in ast.literal_eval(node.value):
                    yield f"{module}.{name}"


def check_coverage(pages):
    anchors = set()
    for path, page in pages.items():
        if path.is_relative_to(SITE / "api"):
            anchors.update(page.anchors)
    for module in ("_core", "interop", "adapters"):
        prefix = f"rtgeomdl.{module}."
        anchors.update(
            {"rtgeomdl." + a[len(prefix) :] for a in anchors if a.startswith(prefix)}
        )
    expected = set(public_names())
    missing = expected - anchors
    if not expected or missing:
        raise SystemExit(f"Missing API documentation: {sorted(missing)}")
    print(f"Documented all {len(expected)} public exports")


def check_links(pages):
    broken = []
    count = 0
    for path, page in pages.items():
        source = path.relative_to(SITE).as_posix()
        for link in page.links:
            url = urljoin(BASE + source, link)
            if not url.startswith(BASE):
                if not urlsplit(link).scheme and not link.startswith("//"):
                    broken.append(f"{source}: {link} leaves the site")
                continue
            target = urlsplit(url.removeprefix(BASE))
            file = SITE / unquote(target.path)
            if file.is_dir():
                file /= "index.html"
            count += 1
            if not file.is_file() or (
                target.fragment
                and (
                    file not in pages
                    or unquote(target.fragment) not in pages[file].anchors
                )
            ):
                broken.append(f"{source}: {link}")
    if broken:
        raise SystemExit("Broken internal links:\n" + "\n".join(broken))
    print(f"Checked {count} internal links across {len(pages)} pages")


if __name__ == "__main__":
    pages = {path: Page(path) for path in SITE.rglob("*.html")}
    check_coverage(pages)
    check_links(pages)
