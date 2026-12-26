"""Merge new papers from the public Google Scholar profile or a CSV export.

    python3 tools/import_scholar.py
If Scholar is unavailable, select all articles in Scholar, choose Export → CSV, and run
    python3 tools/import_scholar.py ~/Downloads/citations.csv
Existing entries keep their curated titles, venue abbreviations, and PDF links.
Check new entries in static/js/papers.js before publishing. Public profiles often
abbreviate authors and venues. CSV exports lack URLs, so they use title searches.
"""

import argparse
import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin
from urllib.request import urlopen

OUTPUT = Path(__file__).resolve().parents[1] / "static" / "js" / "papers.js"
PREFIX = "window.research = "


def key(title):
    return "".join(c for c in title.casefold() if c.isalnum())


def names(authors):
    # Scholar separates authors with semicolons, each written as "Last, First".
    result = []
    for author in authors.split(";"):
        if author.strip():
            result.append(" ".join(reversed(author.strip().split(", ", 1))))
    return ", ".join(result)


class ScholarProfile(HTMLParser):
    """Read only the public article table, including titles with nested markup."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.field = None
        self.has_more = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if attrs.get("id") == "gsc_bpf_more":
            self.has_more = "disabled" not in attrs
        if tag == "tr" and "gsc_a_tr" in classes:
            self.row = {}
        if self.row is None:
            return
        if "gsc_a_at" in classes:
            self.row["href"] = attrs.get("href", "")
            self.field = "Title"
        elif "gs_gray" in classes:
            self.field = "Authors" if "Authors" not in self.row else "Publication"
        elif "gs_oph" in classes:
            self.field = None  # Redundant year inside the venue.
        elif "gsc_a_y" in classes:
            self.field = "Year"

    def handle_data(self, text):
        if self.field:
            self.row[self.field] = self.row.get(self.field, "") + text

    def handle_endtag(self, tag):
        if tag in {"a", "div", "td", "tr"}:
            self.field = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def fetch_profile(url):
    parser = ScholarProfile()
    try:
        with urlopen(url + "&pagesize=100", timeout=20) as response:
            parser.feed(response.read().decode(response.headers.get_content_charset("utf-8")))
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Could not read Scholar ({error}). Try a CSV export.")
    if not parser.rows or parser.has_more:
        raise SystemExit("Profile missing or spans multiple pages. Import a full CSV export.")
    return parser.rows


def merge(data, rows):
    papers = data["papers"]
    seen = {key(item["title"]) for item in papers}
    for line, row in enumerate(rows, 2):
        title = (row.get("Title") or row.get("标题") or "").strip()
        authors = row.get("Authors") or row.get("作者") or ""
        if "href" not in row:
            authors = names(authors)
        year = (row.get("Year") or row.get("年份") or "").strip()
        venue = (row.get("Publication") or row.get("出版物") or "").strip()
        if not key(title):
            raise SystemExit(f"Missing Title at row {line}. Check the Scholar source.")
        if key(title) in seen:
            continue
        if not re.fullmatch(r"[12][0-9]{3}", year) or not authors:
            raise SystemExit(f"Check Year and Authors at row {line}: {title}")
        url = "https://scholar.google.com/scholar?" + urlencode({"q": f'"{title}"'})
        if row.get("href", "").startswith("/citations?"):
            url = urljoin(data["scholar"], row["href"])
        papers.append({
            "title": title,
            "authors": authors,
            "venue": venue,
            "year": int(year),
            "url": url,
        })
        seen.add(key(title))
    papers.sort(key=lambda paper: paper["year"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Optional Scholar CSV export")
    args = parser.parse_args()
    script = OUTPUT.read_text(encoding="utf-8").strip()
    data = json.loads(script.removeprefix(PREFIX).removesuffix(";"))
    previous = len(data["papers"])
    if args.csv:
        with args.csv.open(encoding="utf-8-sig", newline="") as source:
            merge(data, csv.DictReader(source))
    else:
        merge(data, fetch_profile(data["scholar"]))
    added = len(data["papers"]) - previous
    if added:
        OUTPUT.write_text(PREFIX + json.dumps(data, indent=2, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Added {added} paper(s). Total: {len(data['papers'])}.")


if __name__ == "__main__":
    main()
