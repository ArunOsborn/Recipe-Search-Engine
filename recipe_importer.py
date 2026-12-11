import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag


SCHEMA_VERSION = 1
DEFAULT_ALLOWED_TYPES = ("image/jpeg", "image/png", "image/webp")
REQUEST_HEADERS = {
    "User-Agent": "PortfolioRecipeImporter/1.0",
    "Accept": "text/html,application/xhtml+xml",
}

COOKING_ACTIONS = (
    "add",
    "arrange",
    "bake",
    "beat",
    "blanch",
    "boil",
    "brown",
    "chop",
    "coat",
    "combine",
    "cook",
    "cool",
    "cover",
    "cut",
    "dice",
    "drain",
    "dress",
    "fry",
    "grate",
    "grill",
    "heat",
    "knead",
    "marinate",
    "mash",
    "mix",
    "peel",
    "poach",
    "pour",
    "preheat",
    "reduce",
    "rest",
    "roast",
    "roll",
    "season",
    "serve",
    "simmer",
    "slice",
    "soak",
    "steam",
    "stir",
    "strain",
    "toast",
    "toss",
    "whisk",
)

_FRACTIONS = {
    "⅛": 1 / 8,
    "¼": 1 / 4,
    "⅓": 1 / 3,
    "⅜": 3 / 8,
    "½": 1 / 2,
    "⅝": 5 / 8,
    "⅔": 2 / 3,
    "¾": 3 / 4,
    "⅞": 7 / 8,
}
_UNICODE_FRACTION_RE = re.compile("|".join(map(re.escape, _FRACTIONS)))
_NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
_QUANTITY_RE = re.compile(rf"^\s*({_NUMBER})\s*(?:-|–|—|to)\s*({_NUMBER})\b", re.I)
_SINGLE_QUANTITY_RE = re.compile(rf"^\s*({_NUMBER})(?![\d/])\s*", re.I)
_UNIT_RE = re.compile(
    r"^(grams?|kilograms?|kg|milligrams?|mg|millilitres?|milliliters?|ml|"
    r"litres?|liters?|l|ounces?|oz|pounds?|lb|lbs|teaspoons?|tsp|tablespoons?|"
    r"tbsp|cups?|cloves?|cans?|tins?|packets?|packages?|slices?|pinches?|bunches?)\b",
    re.I,
)


@dataclass
class Candidate:
    schemaVersion: int
    sourceUrl: str
    name: str
    description: str | None
    story: str | None
    authorName: str
    ingredients: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    images: list[dict[str, Any]]
    warnings: list[str]
    extraction: dict[str, Any]
    rights: dict[str, bool]
    approved: bool = False
    approvedBy: str | None = None
    approvedAt: str | None = None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_clean_text(item) for item in value)
    if isinstance(value, dict):
        return _clean_text(value.get("name") or value.get("text") or value.get("@value"))
    text = str(value)
    if "<" not in text and ">" not in text:
        return " ".join(text.split())
    soup = BeautifulSoup(text, "lxml")
    return " ".join(soup.get_text(" ", strip=True).split())


def _type_is(node: dict[str, Any], expected: str) -> bool:
    node_type = node.get("@type")
    if isinstance(node_type, list):
        return expected in node_type
    return node_type == expected


def _walk_json(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _recipe_nodes(soup: BeautifulSoup) -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            payload = json.loads(script.get_text())
        except (TypeError, json.JSONDecodeError):
            continue
        recipes.extend(node for node in _walk_json(payload) if _type_is(node, "Recipe"))
    return recipes


def _author_name(value: Any) -> str:
    if isinstance(value, list):
        for item in value:
            name = _author_name(item)
            if name:
                return name
        return ""
    if isinstance(value, dict):
        return _clean_text(value.get("name"))
    return _clean_text(value)


def _image_urls(value: Any, base_url: str) -> list[str]:
    urls: list[str] = []
    if isinstance(value, list):
        for item in value:
            urls.extend(_image_urls(item, base_url))
    elif isinstance(value, dict):
        candidate = value.get("url") or value.get("contentUrl")
        urls.extend(_image_urls(candidate, base_url))
    elif isinstance(value, str) and value.strip():
        url = urljoin(base_url, value.strip())
        if url not in urls:
            urls.append(url)
    return urls


def _instruction_texts(value: Any) -> list[str]:
    instructions: list[str] = []
    if isinstance(value, list):
        for item in value:
            instructions.extend(_instruction_texts(item))
    elif isinstance(value, dict):
        if _type_is(value, "HowToSection"):
            instructions.extend(_instruction_texts(value.get("itemListElement")))
        elif value.get("text"):
            text = _clean_text(value["text"])
            if text:
                instructions.append(text)
        elif value.get("itemListElement"):
            instructions.extend(_instruction_texts(value["itemListElement"]))
        elif value.get("name"):
            text = _clean_text(value["name"])
            if text:
                instructions.append(text)
    elif isinstance(value, str):
        text = _clean_text(value)
        if text:
            instructions.append(text)
    return instructions


def _parse_number(value: str) -> float:
    value = value.strip()
    if " " in value:
        whole, fraction = value.split(None, 1)
        return float(whole) + _parse_number(fraction)
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    return float(value)


def _normalise_fractions(text: str) -> str:
    text = re.sub(
        r"(\d+)\s*([⅛¼⅓⅜½⅝⅔¾⅞])",
        lambda match: str(int(match.group(1)) + _FRACTIONS[match.group(2)]),
        text,
    )
    return _UNICODE_FRACTION_RE.sub(
        lambda match: str(_FRACTIONS[match.group(0)]), text
    )


def parse_ingredient(raw_text: str) -> dict[str, Any]:
    raw_text = _clean_text(raw_text)
    text = _normalise_fractions(raw_text)
    result: dict[str, Any] = {
        "rawText": raw_text,
        "name": raw_text,
        "quantity": None,
        "quantityMax": None,
        "unit": None,
        "confidence": 1.0 if not raw_text else 0.25,
        "warnings": [],
    }

    range_match = _QUANTITY_RE.match(text)
    if range_match:
        try:
            result["quantity"] = _parse_number(range_match.group(1))
            result["quantityMax"] = _parse_number(range_match.group(2))
            text = text[range_match.end():].lstrip()
            result["confidence"] = 0.8
        except (ValueError, ZeroDivisionError):
            result["warnings"].append("Quantity could not be parsed.")
    else:
        quantity_match = _SINGLE_QUANTITY_RE.match(text)
        if quantity_match:
            try:
                result["quantity"] = _parse_number(quantity_match.group(1))
                text = text[quantity_match.end():].lstrip()
                result["confidence"] = 0.8
            except (ValueError, ZeroDivisionError):
                result["warnings"].append("Quantity could not be parsed.")

    unit_match = _UNIT_RE.match(text)
    if unit_match:
        result["unit"] = unit_match.group(1).lower()
        text = text[unit_match.end():].lstrip()
        if result["quantity"] is not None:
            result["confidence"] = 0.95

    if text:
        result["name"] = text
    if result["quantity"] is None:
        result["warnings"].append("No numeric quantity was inferred; raw text was preserved.")
    if result["quantity"] is not None and result["quantity"] <= 0:
        result["warnings"].append("Inferred quantity is not positive.")
        result["quantity"] = None
        result["quantityMax"] = None
    return result


def _actions_for_step(instruction: str) -> list[dict[str, Any]]:
    words = re.findall(r"[A-Za-z]+", instruction.lower())
    actions: list[dict[str, Any]] = []
    for action in COOKING_ACTIONS:
        if action in words:
            actions.append({"name": action, "equipment": [], "confidence": 0.7})
    return actions


def _normalise_url(value: str, base_url: str = "") -> str:
    value = urljoin(base_url, value.strip()) if value else ""
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return urlunparse(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", "", "", "")
    )


def _fallback_source_url(soup: BeautifulSoup, requested_url: str) -> str:
    for selector, attribute in (
        ('link[rel="canonical"]', "href"),
        ('meta[property="og:url"]', "content"),
    ):
        tag = soup.select_one(selector)
        if isinstance(tag, Tag) and tag.get(attribute):
            normalised = _normalise_url(str(tag[attribute]), requested_url)
            if normalised:
                return normalised
    return _normalise_url(requested_url)


def _meta_content(soup: BeautifulSoup, selectors: list[str]) -> str:
    for selector in selectors:
        tag = soup.select_one(selector)
        if isinstance(tag, Tag):
            value = tag.get("content") or tag.get("href")
            if value:
                return _clean_text(value)
    return ""


def _semantic_items(soup: BeautifulSoup, selectors: list[str]) -> list[str]:
    for selector in selectors:
        block = soup.select_one(selector)
        if not block:
            continue
        values = [
            _clean_text(item)
            for item in block.select("li, p")
            if _clean_text(item)
        ]
        if values:
            return values
    return []


def extract_candidate_from_soup(
    soup: BeautifulSoup, source_url: str = "", source: str = ""
) -> Candidate:
    recipes = _recipe_nodes(soup)
    if not recipes:
        raise ValueError("Page does not contain schema.org Recipe JSON-LD.")
    recipe = recipes[0]
    canonical_url = _normalise_url(_clean_text(recipe.get("url")), source_url)
    if not canonical_url:
        canonical_url = _fallback_source_url(soup, source_url)
    name = _clean_text(recipe.get("name") or recipe.get("headline"))
    if not name:
        heading = soup.select_one("main h1, article h1, h1")
        name = _clean_text(heading)
    description = (
        _clean_text(recipe.get("description"))
        or _meta_content(
            soup,
            ['meta[name="description"]', 'meta[property="og:description"]'],
        )
        or None
    )
    author = _author_name(recipe.get("author")) or _meta_content(
        soup, ['meta[name="author"]']
    )
    if not author:
        author_tag = soup.select_one('[rel~="author"]')
        author = _clean_text(author_tag)
    author = author or "Unknown"
    raw_ingredients = recipe.get("recipeIngredient") or []
    if not isinstance(raw_ingredients, list):
        raw_ingredients = [raw_ingredients]
    if not raw_ingredients:
        raw_ingredients = _semantic_items(
            soup,
            [
                ".recipe-ingredients",
                ".ingredients-list",
                ".ingredients",
                "#ingredients",
            ],
        )
    ingredients = [
        parse_ingredient(_clean_text(ingredient))
        for ingredient in raw_ingredients
        if _clean_text(ingredient)
    ]
    raw_steps = _instruction_texts(recipe.get("recipeInstructions"))
    if not raw_steps:
        raw_steps = _semantic_items(
            soup,
            [
                ".method-steps",
                ".recipe-method",
                ".directions",
                ".instructions",
                ".method",
                "#method",
            ],
        )
    steps = [
        {
            "order": index,
            "instruction": instruction,
            "ingredients": [],
            "actions": _actions_for_step(instruction),
            "warnings": (
                ["Action names were inferred from instruction text and require review."]
                if _actions_for_step(instruction)
                else ["No actions were inferred."]
            ),
        }
        for index, instruction in enumerate(raw_steps)
    ]
    image_values = _image_urls(
        recipe.get("image") or recipe.get("thumbnailUrl"), canonical_url
    )
    if not image_values:
        fallback_image = _meta_content(
            soup, ['meta[property="og:image"]', 'meta[name="twitter:image"]']
        )
        image_values = _image_urls(fallback_image, canonical_url)
    images = [
        {
            "url": url,
            "name": Path(urlparse(url).path).name or f"recipe-image-{index + 1}",
            "rightsConfirmed": False,
        }
        for index, url in enumerate(dict.fromkeys(image_values))
    ]

    warnings: list[str] = []
    if not canonical_url:
        warnings.append("No canonical HTTP(S) source URL was found.")
    if author == "Unknown":
        warnings.append("The source did not provide an author name.")
    if not ingredients:
        warnings.append("No ingredients were extracted.")
    if not steps:
        warnings.append("No instructions were extracted.")
    if len(ingredients) and any(item["warnings"] for item in ingredients):
        warnings.append("One or more ingredients require parsing review.")
    if not images:
        warnings.append("No recipe image URL was found.")

    return Candidate(
        schemaVersion=SCHEMA_VERSION,
        sourceUrl=canonical_url,
        name=name,
        description=description,
        story=description,
        authorName=author,
        ingredients=ingredients,
        steps=steps,
        images=images,
        warnings=warnings,
        extraction={
            "source": source,
            "method": "schema.org Recipe JSON-LD",
            "sourceHost": urlparse(canonical_url).netloc,
        },
        rights={"copyText": False, "copyImages": False},
    )


def extract_candidate(html: str, source_url: str = "", source: str = "") -> Candidate:
    return extract_candidate_from_soup(
        BeautifulSoup(html, "lxml"), source_url=source_url, source=source
    )


def candidate_filename(candidate: Candidate) -> str:
    key = candidate.sourceUrl or candidate.name or "recipe"
    slug = re.sub(r"[^a-z0-9]+", "-", candidate.name.lower()).strip("-")[:70]
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"{slug or 'recipe'}-{digest}.json"


def save_candidate(candidate: Candidate, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / candidate_filename(candidate)
    path.write_text(json.dumps(asdict(candidate), indent=2), encoding="utf-8")
    return path


def write_extraction_report(paths: list[Path]) -> Path:
    candidates = [load_candidate(path) for path in paths]
    report = {
        "processed": len(candidates),
        "fieldCoverage": {
            "name": sum(bool(item.name) for item in candidates),
            "sourceUrl": sum(bool(item.sourceUrl) for item in candidates),
            "author": sum(item.authorName != "Unknown" for item in candidates),
            "story": sum(bool(item.story) for item in candidates),
            "ingredients": sum(bool(item.ingredients) for item in candidates),
            "steps": sum(bool(item.steps) for item in candidates),
            "images": sum(bool(item.images) for item in candidates),
        },
        "reviewRequired": sum(item.warnings != [] for item in candidates),
        "hosts": {},
    }
    hosts = report["hosts"]
    for candidate in candidates:
        host = urlparse(candidate.sourceUrl).netloc or "unknown"
        hosts[host] = hosts.get(host, 0) + 1
    output = paths[0].parent / "extraction-report.json" if paths else Path(
        "extraction-report.json"
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output


def load_candidate(path: Path) -> Candidate:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported candidate schema version: {data.get('schemaVersion')}")
    return Candidate(**data)


def extract_file(path: Path, output_dir: Path) -> Path:
    html = path.read_text(encoding="utf-8")
    candidate = extract_candidate(html, source=str(path))
    return save_candidate(candidate, output_dir)


def fetch_html(url: str, cache_dir: Path, allowed_domains: set[str], refresh: bool) -> str:
    normalised = _normalise_url(url)
    if not normalised:
        raise ValueError(f"Invalid HTTP(S) URL: {url}")
    host = urlparse(normalised).netloc.lower()
    if host not in allowed_domains:
        raise ValueError(f"Domain is not allowed: {host}")
    key = hashlib.sha256(normalised.encode()).hexdigest()
    cache_path = cache_dir / host / f"{key}.html"
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")
    robots_url = f"{urlparse(normalised).scheme}://{host}/robots.txt"
    robots_response = requests.get(robots_url, headers=REQUEST_HEADERS, timeout=10)
    if robots_response.status_code == 200:
        robots = RobotFileParser(robots_url)
        robots.parse(robots_response.text.splitlines())
        if not robots.can_fetch(REQUEST_HEADERS["User-Agent"], normalised):
            raise ValueError(f"robots.txt disallows this URL: {normalised}")
    time.sleep(1)
    response = requests.get(normalised, headers=REQUEST_HEADERS, timeout=20)
    response.raise_for_status()
    final_host = urlparse(response.url).netloc.lower()
    if final_host not in allowed_domains:
        raise ValueError(f"URL redirected to a domain that is not allowed: {final_host}")
    if "html" not in response.headers.get("content-type", "").lower():
        raise ValueError(f"Expected HTML but received {response.headers.get('content-type')}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    return response.text


def extract_url(
    url: str, output_dir: Path, cache_dir: Path, allowed_domains: set[str], refresh: bool
) -> Path:
    html = fetch_html(url, cache_dir, allowed_domains, refresh)
    candidate = extract_candidate(html, source_url=url, source=url)
    return save_candidate(candidate, output_dir)


def approve_candidate(
    path: Path, reviewer: str, copy_text: bool, copy_images: bool
) -> Path:
    candidate = load_candidate(path)
    if not reviewer.strip():
        raise ValueError("Reviewer name is required.")
    candidate.approved = True
    candidate.approvedBy = reviewer.strip()
    candidate.approvedAt = datetime.now(timezone.utc).isoformat()
    candidate.rights = {"copyText": copy_text, "copyImages": copy_images}
    for image in candidate.images:
        image["rightsConfirmed"] = copy_images
    path.write_text(json.dumps(asdict(candidate), indent=2), encoding="utf-8")
    return path


def _download_image(url: str, allowed_domains: set[str], image_dir: Path) -> Path:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in allowed_domains:
        raise ValueError(f"Image domain is not allowed: {parsed.netloc}")
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    final_host = urlparse(response.url).netloc.lower()
    if final_host not in allowed_domains:
        raise ValueError(f"Image redirected to a domain that is not allowed: {final_host}")
    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in DEFAULT_ALLOWED_TYPES:
        raise ValueError(f"Unsupported image type {content_type!r} for {url}")
    if len(response.content) > 10 * 1024 * 1024:
        raise ValueError(f"Image exceeds 10 MiB: {url}")
    extension = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[
        content_type
    ]
    path = image_dir / f"{hashlib.sha256(response.content).hexdigest()[:16]}{extension}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def import_candidate(
    path: Path,
    api_url: str,
    token: str,
    allowed_domains: set[str],
    work_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    candidate = load_candidate(path)
    if not candidate.approved:
        raise ValueError("Candidate is not approved.")
    if not candidate.rights["copyText"]:
        raise ValueError("Text-copy rights are not confirmed for this candidate.")
    if not token.strip():
        raise ValueError("Import token is required.")

    images: list[tuple[str, bytes, str]] = []
    image_names = [image.get("name", "") for image in candidate.images]
    if candidate.rights["copyImages"]:
        for image in candidate.images:
            image_path = _download_image(image["url"], allowed_domains, work_dir)
            mime = {
                ".jpg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
            }[image_path.suffix]
            images.append((image_path.name, image_path.read_bytes(), mime))
    payload = asdict(candidate)
    payload["approved"] = True
    payload["images"] = image_names if candidate.rights["copyImages"] else []
    if dry_run:
        return {"dryRun": True, "candidate": candidate_filename(candidate), "images": len(images)}

    files = [("images", (name, data, mime)) for name, data, mime in images]
    response = requests.post(
        f"{api_url.rstrip('/')}/recipes/import",
        headers={"X-Import-Token": token},
        data={"candidate": json.dumps(payload)},
        files=files,
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _hosts(value: str) -> set[str]:
    return {
        urlparse(item if "://" in item else f"https://{item}").netloc.lower()
        for item in value.split(",")
        if item.strip()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and import recipe pages")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract")
    extract.add_argument("source", help="Local HTML file, directory, or HTTP(S) URL")
    extract.add_argument("--output", type=Path, default=Path("import-candidates"))
    extract.add_argument("--cache", type=Path, default=Path("import-cache"))
    extract.add_argument("--allowed-domains", default="www.bbcgoodfood.com,www.hellofresh.co.uk")
    extract.add_argument("--refresh", action="store_true")

    approve = commands.add_parser("approve")
    approve.add_argument("candidate", type=Path)
    approve.add_argument("--by", required=True)
    approve.add_argument("--copy-text", action="store_true")
    approve.add_argument("--copy-images", action="store_true")

    send = commands.add_parser("import")
    send.add_argument("candidate", type=Path)
    send.add_argument("--api-url", default="http://localhost:3000")
    send.add_argument("--token", default=os.environ.get("RECIPE_IMPORT_TOKEN", ""))
    send.add_argument(
        "--allowed-image-domains",
        default="images.immediate.co.uk,img.hellofresh.com",
    )
    send.add_argument("--work-dir", type=Path, default=Path("import-work"))
    send.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "extract":
        paths: list[Path] = []
        source = args.source
        if source.startswith(("http://", "https://")):
            paths.append(
                extract_url(
                    source,
                    args.output,
                    args.cache,
                    _hosts(args.allowed_domains),
                    args.refresh,
                )
            )
        else:
            input_path = Path(source)
            files = [input_path] if input_path.is_file() else sorted(input_path.rglob("*.html"))
            for file in files:
                try:
                    paths.append(extract_file(file, args.output))
                except ValueError as error:
                    print(f"Skipped {file}: {error}")
        for path in paths:
            print(path)
        if paths:
            print(f"Coverage report: {write_extraction_report(paths)}")
    elif args.command == "approve":
        print(approve_candidate(args.candidate, args.by, args.copy_text, args.copy_images))
    elif args.command == "import":
        result = import_candidate(
            args.candidate,
            args.api_url,
            args.token,
            _hosts(args.allowed_image_domains),
            args.work_dir,
            args.dry_run,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
