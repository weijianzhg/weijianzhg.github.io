#!/usr/bin/env python3
"""Check the generated homepage, feed entries, assets and preserved URLs before publishing."""
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "_site"
# The highlighted essays, read from the same data file the pages use.
FEATURED = set(re.findall(r"^\s+url:\s*(\S+)", (ROOT / "_data/start_here.yml").read_text(), re.M))
assert len(FEATURED) == 3, "Highlight three essays in _data/start_here.yml"
LATEST_COUNT = 5
FOLLOW = {
    "https://notesfromzero.substack.com/subscribe",
    "https://notesfromzero.substack.com",
    "https://latticeworkofmodels.substack.com",
    "https://runthethesis.substack.com/",
    "https://x.com/Weijian",
    "https://www.linkedin.com/in/weijianzhg",
}


class Homepage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.h1 = 0
        self.scripts = 0
        self.ids = set()
        self.links = []
        self.assets = []
        self.featured = []
        self.latest = []
        self.latest_titles = []
        self.in_latest = False
        self.in_title = False
        self.text = []
        self.json_ld = []
        self.in_json_ld = False
        self.meta = {}
        self.title = ""
        self.in_page_title = False
        self.canonical = None
        self.images = []
        self.og_image = None

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        self.h1 += tag == "h1"
        self.in_json_ld = tag == "script" and attrs.get("type") == "application/ld+json" or self.in_json_ld
        if tag == "script":
            if self.in_json_ld:
                self.json_ld.append("")
            else:
                self.scripts += 1
        if tag == "title":
            self.in_page_title = True
        if tag == "meta":
            self.meta[attrs.get("name", attrs.get("property"))] = attrs.get("content", "")
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a":
            self.links.append(attrs.get("href", ""))
            if attrs.get("class") == "essay":
                self.featured.append(attrs["href"])
            self.in_latest = attrs.get("class") == "latest-post"
            if self.in_latest:
                self.latest.append(attrs["href"])
        if tag == "h4" and self.in_latest:
            self.in_title = True
            self.latest_titles.append("")
        if tag == "img":
            self.images.append(attrs)
        if tag == "meta" and attrs.get("property") == "og:image":
            self.og_image = attrs["content"]
        if tag == "link":
            if attrs.get("rel") == "canonical":
                self.canonical = attrs["href"]
            if attrs.get("href", "").startswith("/"):
                self.assets.append(attrs["href"])
        if tag == "meta" and attrs.get("name") == "robots":
            assert "noindex" not in attrs.get("content", "")

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_json_ld = False
        if tag == "title":
            self.in_page_title = False
        if tag == "h4":
            self.in_title = False
        if tag == "a":
            self.in_latest = False

    def handle_data(self, data):
        if self.in_json_ld:
            self.json_ld[-1] += data
        if self.in_page_title:
            self.title += data
        self.text.append(data)
        if self.in_title:
            self.latest_titles[-1] += data


def main():
    html = (BUILD / "index.html").read_text()
    page = Homepage()
    page.feed(html)
    assert page.h1 == 1 and page.scripts == 0, "Homepage must be static HTML with one main heading"
    assert page.canonical == "https://weijian.ai/"
    assert set(page.featured) == FEATURED and len(page.featured) == len(FEATURED), "Keep the highlighted essays"
    assert len(page.latest) == LATEST_COUNT and len(set(page.latest)) == LATEST_COUNT
    assert not set(page.latest) & FEATURED, "Latest writing must not repeat the highlights"
    text = " ".join(" ".join(page.text).split())
    assert "I build AI for financial services" in text
    assert "EdgeForager" in text and "TT" in text, "Mention the open-source projects"
    assert {
        "https://github.com/weijianzhg/edgeforager",
        "https://github.com/tunedtensor/TT",
    } <= set(page.links), "Keep the open-source project links"
    assert FOLLOW <= set(page.links), "Keep the subscribe link and every place to follow"
    assert "work" not in page.ids and "work-heading" not in page.ids, "Keep project details on the work page"
    assert "Run the Thesis" in text, "Include the market-insights publication"
    assert {"/building/", "/about/"} <= set(page.links), "Keep navigation to work and about"
    assert "Marex" in text and "PhD in applied mathematics" in text
    assert any(node["@type"] == "Person" for node in json.loads(page.json_ld[0])["@graph"])
    for image in page.images:
        assert image.get("alt"), "Images need alt text"
        sources = [image["src"]] + [part.split()[0] for part in image.get("srcset", "").split(",") if part.strip()]
        for src in sources:
            assert (BUILD / src.lstrip("/")).is_file(), f"Missing image: {src}"
    assert page.og_image and page.og_image.startswith("https://weijian.ai/"), "Share image must be an absolute URL"
    assert (BUILD / urlsplit(page.og_image).path.lstrip("/")).is_file(), "Missing share image"
    assert "↗" not in text, "Use SVG link arrows so phones cannot render them as emoji"
    assert "wz." not in text and "Three directions" not in text
    assert "/_next/" not in html and "{{" not in html and "{%" not in html
    for href in page.links:
        if href.startswith("#"):
            assert href[1:] in page.ids, f"Broken section link: {href}"
    for href in page.assets:
        assert (BUILD / urlsplit(href).path.lstrip("/")).is_file(), f"Missing asset: {href}"
    css = (BUILD / "assets/editorial/editorial.css").read_text()
    assert ".home-hero" in css and ".latest-post" in css
    for href in re.findall(r"url\(['\"]?([^)'\"]+)", css):
        if href.startswith("/"):
            assert (BUILD / href.lstrip("/")).is_file(), f"Missing font: {href}"
    entries = ET.parse(ROOT / "_cache/notesfromzero.substack.com_feed.xml").findall("./channel/item")
    originals = []
    candidates = []
    for source in sorted((ROOT / "_posts").glob("*.html"), reverse=True):
        # The importer writes a single JSON object as YAML front matter.
        _, header, body = source.read_text().split("---\n", 2)
        post = json.loads(header)
        originals.append(post)
        url = post["permalink"]
        output = BUILD / url.lstrip("/") / "index.html"
        assert output.read_text() == body, f"Article HTML changed during rendering: {url}"
        assert f'rel="canonical" href="https://weijian.ai{url}"' in body
        date = datetime.fromisoformat(post["date"]).replace(tzinfo=timezone.utc)
        candidates.append((date, url, post["title"]))
    for item in entries:
        url, title = item.findtext("link"), item.findtext("title")
        if any(post.get("substack_url") == url or (
            post["publication"] == "notesfromzero.substack.com" and post["title"].strip() == title.strip()
        ) for post in originals):
            continue
        candidates.append((parsedate_to_datetime(item.findtext("pubDate")), url, title))
    expected = []
    seen = set(FEATURED)
    for _, url, title in sorted(candidates, key=lambda row: row[0], reverse=True):
        if url not in seen:
            expected.append((url, title))
            seen.add(url)
    assert list(zip(page.latest, page.latest_titles)) == expected[:LATEST_COUNT], "Check latest native and feed posts"
    # Verify the rendered professional pages, metadata and crawlable project paths.
    profile_pages = {}
    for path, url in [("index.html", "/"), ("building/index.html", "/building/"),
                      ("writing/index.html", "/writing/"), ("about/index.html", "/about/")]:
        parsed = Homepage()
        parsed.feed((BUILD / path).read_text())
        profile_pages[url] = parsed
        assert parsed.h1 == 1 and parsed.scripts == 0, f"Static main heading: {url}"
        assert parsed.canonical == "https://weijian.ai" + url, (url, parsed.canonical)
        assert parsed.title and parsed.meta.get("description")
        for key in ("twitter:title", "twitter:description", "twitter:image", "og:title", "og:description", "og:url"):
            assert parsed.meta.get(key), f"Missing {key}: {url}"
        assert "/about/" in parsed.links, f"Missing About navigation: {url}"
    assert len({p.title for p in profile_pages.values()}) == len(profile_pages)
    assert len({p.meta["description"] for p in profile_pages.values()}) == len(profile_pages)
    work = profile_pages["/building/"]
    assert {"open-source", "other-projects"} <= work.ids
    assert {
        "https://github.com/weijianzhg/edgeforager",
        "https://github.com/weijianzhg/edgeforager/blob/main/CONTRIBUTING.md",
        "https://github.com/tunedtensor/TT",
        "https://github.com/tunedtensor/TT/blob/main/CONTRIBUTING.md",
        "https://huggingface.co/tunedtensor/email-triage-v1-gguf",
    } <= set(work.links)
    assert "https://runthethesis.substack.com/" in profile_pages["/writing/"].links
    about_schema = [json.loads(block) for block in profile_pages["/about/"].json_ld]
    assert any(block.get("@type") == "ProfilePage" and
               block["mainEntity"]["@id"] == "https://weijian.ai/#person" for block in about_schema)
    sitemap = ET.parse(BUILD / "sitemap.xml")
    assert "https://weijian.ai/about/" in {loc.text for loc in sitemap.findall(".//{*}loc")}
    for path in ["building/index.html", "writing/index.html", "about/index.html", "lattice-graph.html"]:
        assert (BUILD / path).is_file(), f"Preserve existing URL: {path}"
    assert (BUILD / "CNAME").read_text().strip() == "weijian.ai"
    print("Editorial pages verified: current feed, project links, profile, metadata, structured data, sitemap, assets and domain.")


if __name__ == "__main__":
    main()
