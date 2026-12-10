import ipaddress
import json
import os
import socket
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
import requests

from src.utils import extract_brand_from_url

load_dotenv()

MAX_URL_LENGTH = 2048
MAX_HTML_BYTES = 5 * 1024 * 1024
MAX_CLASSIFIER_CHARS = 4000
VALID_CATEGORIES = {"B-CORP", "GOTS_ORGANIC", "FSC_PACKAGING", "VEGAN_PETA", "GENERAL"}

_classifier_llm: Optional[ChatGroq] = None


def _get_classifier_llm() -> ChatGroq:
    global _classifier_llm
    if _classifier_llm is None:
        model_name = (
            os.getenv("GROQ_CLASSIFIER_MODEL")
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-20b"
        ).strip()
        _classifier_llm = ChatGroq(model=model_name, temperature=0.0)
    return _classifier_llm


def validate_target_url(target_url: str) -> Tuple[bool, str]:
    """
    Validates that target_url is a well-formed http/https URL and does not target
    localhost, loopback, link-local, or private network addresses.
    """
    if not isinstance(target_url, str) or not target_url.strip():
        return False, "URL is empty or invalid."

    cleaned = target_url.strip()
    if len(cleaned) > MAX_URL_LENGTH:
        return False, f"URL exceeds maximum length of {MAX_URL_LENGTH} characters."

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, "Only http and https URLs are supported."

    host = parsed.hostname
    if not host:
        return False, "URL is missing a valid hostname."

    lowered_host = host.lower()
    if lowered_host in ("localhost", "0.0.0.0") or lowered_host.endswith(".local"):
        return False, "Local or internal hostnames are not allowed."

    # Check direct IP addresses first
    try:
        ip_obj = ipaddress.ip_address(lowered_host)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
        ):
            return False, "Private, loopback, or reserved IP addresses are not allowed."
        return True, ""
    except ValueError:
        pass

    # Resolve hostname if possible and block private/loopback/link-local targets
    try:
        addr_info = socket.getaddrinfo(host, None)
        for info in addr_info:
            ip_str = info[4][0]
            try:
                ip_obj = ipaddress.ip_address(ip_str)
                if (
                    ip_obj.is_private
                    or ip_obj.is_loopback
                    or ip_obj.is_link_local
                    or ip_obj.is_reserved
                    or ip_obj.is_multicast
                    or ip_obj.is_unspecified
                ):
                    return False, "Target host resolves to a restricted network address."
            except ValueError:
                continue
    except socket.gaierror:
        # Allow DNS resolution to occur in ScraperAPI if local DNS is restricted,
        # while still enforcing scheme and host rules above.
        return True, ""

    return True, ""


def _extract_balanced_json_array(text: str) -> Optional[str]:
    """Extracts the first balanced JSON array [...] from text, respecting quoted strings."""
    if not text:
        return None

    start_idx = text.find("[")
    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i in range(start_idx, len(text)):
        ch = text[i]

        if in_string:
            if escape_next:
                escape_next = False
            elif ch == "\\":
                escape_next = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]

    return None


def repair_truncated_json(text: str) -> List[Dict[str, Any]]:
    """Safely extracts and parses a JSON array of claim objects from LLM output."""
    if not text or not isinstance(text, str):
        return []

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    balanced = _extract_balanced_json_array(cleaned)
    candidates: List[str] = []
    if balanced:
        candidates.append(balanced)

    if cleaned.startswith("[") and not balanced:
        repaired = cleaned
        if repaired.count('"') % 2 != 0:
            repaired += '"'
        if not repaired.rstrip().endswith("}"):
            repaired += "}"
        if not repaired.rstrip().endswith("]"):
            repaired += "]"
        repaired_balanced = _extract_balanced_json_array(repaired)
        if repaired_balanced:
            candidates.append(repaired_balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except Exception:
            continue

    return []


def _extract_jsonld_descriptions(soup: BeautifulSoup) -> List[str]:
    """Pulls product/organization descriptions from standard JSON-LD blocks before script removal."""
    snippets: List[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            desc = node.get("description")
            name = node.get("name")
            if isinstance(desc, str) and desc.strip():
                clean_desc = " ".join(BeautifulSoup(desc, "html.parser").get_text(" ", strip=True).split())
                if len(clean_desc) >= 20:
                    prefix = f"{name.strip()}: " if isinstance(name, str) and name.strip() else ""
                    snippets.append(f"{prefix}{clean_desc}")
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    for script_tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script_tag.string or script_tag.get_text() or ""
        if not raw.strip():
            continue
        try:
            _walk(json.loads(raw))
        except Exception:
            continue

    return snippets


def _extract_next_data_snippets(soup: BeautifulSoup, max_snippets: int = 30) -> List[str]:
    """Extracts human-readable text strings from __NEXT_DATA__ JSON before script tags are removed."""
    script_el = soup.find("script", id="__NEXT_DATA__")
    raw = (script_el.string or script_el.get_text() or "") if script_el else ""
    if not raw.strip():
        return []

    try:
        payload = json.loads(raw)
    except Exception:
        return []

    snippets: List[str] = []
    seen: set[str] = set()
    skip_keys = {"buildId", "assetPrefix", "scriptLoader", "__N_SSP", "page", "query"}

    def _walk(node: Any) -> None:
        if len(snippets) >= max_snippets:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k in skip_keys:
                    continue
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            cleaned = " ".join(BeautifulSoup(node, "html.parser").get_text(" ", strip=True).split())
            if 25 <= len(cleaned) <= 600 and not cleaned.startswith(("http://", "https://", "/")):
                if cleaned not in seen:
                    seen.add(cleaned)
                    snippets.append(cleaned)

    _walk(payload)
    return snippets


def extract_text_with_surgeon(html_content: str, url: str) -> Tuple[str, str]:
    """Surgically extracts deduplicated product/sustainability text while stripping boilerplate."""
    soup = BeautifulSoup(html_content, "html.parser")

    meta_brand = soup.find("meta", property="og:site_name")
    brand_candidate = ""
    if meta_brand and meta_brand.get("content"):
        brand_candidate = str(meta_brand["content"]).strip()

    fallback_brand = extract_brand_from_url(url)
    brand_name = brand_candidate if brand_candidate else fallback_brand

    seen_snippets: set[str] = set()
    collected_chunks: List[str] = []

    if soup.title and soup.title.string:
        title_txt = " ".join(soup.title.string.split())
        if len(title_txt) >= 10:
            seen_snippets.add(title_txt)
            collected_chunks.append(title_txt)

    for h1 in soup.find_all("h1"):
        h1_txt = " ".join(h1.get_text(" ", strip=True).split())
        if len(h1_txt) >= 10 and h1_txt not in seen_snippets:
            seen_snippets.add(h1_txt)
            collected_chunks.append(h1_txt)

    for ld_snippet in _extract_jsonld_descriptions(soup):
        if ld_snippet not in seen_snippets:
            seen_snippets.add(ld_snippet)
            collected_chunks.append(ld_snippet)

    for next_snippet in _extract_next_data_snippets(soup):
        if next_snippet not in seen_snippets:
            seen_snippets.add(next_snippet)
            collected_chunks.append(next_snippet)

    for meta_tag in soup.find_all("meta"):
        meta_name = (meta_tag.get("name") or meta_tag.get("property") or "").lower()
        if meta_name in ("description", "og:description", "twitter:description"):
            content = " ".join(str(meta_tag.get("content") or "").split())
            if len(content) >= 25 and content not in seen_snippets:
                seen_snippets.add(content)
                collected_chunks.append(content)

    for element in soup(
        ["script", "style", "noscript", "svg", "form", "nav", "header", "footer", "button", "aside"]
    ):
        element.decompose()

    target_classes = [
        "product",
        "description",
        "sustainability",
        "materials",
        "details",
        "content",
        "about",
        "philosophy",
    ]
    for class_name in target_classes:
        elements = soup.find_all(class_=lambda x: isinstance(x, str) and class_name in x.lower())
        for el in elements:
            snippet = " ".join(el.get_text(separator=" ", strip=True).split())
            if len(snippet) >= 25 and snippet not in seen_snippets:
                seen_snippets.add(snippet)
                collected_chunks.append(snippet)

    claims_text = " ".join(collected_chunks)

    if len(claims_text.strip()) < 100:
        paragraphs = soup.find_all("p")
        para_chunks: List[str] = []
        for p in paragraphs:
            txt = " ".join(p.get_text(strip=True).split())
            if len(txt) > 20 and txt not in seen_snippets:
                seen_snippets.add(txt)
                para_chunks.append(txt)
            if len(para_chunks) >= 25:
                break
        if para_chunks:
            claims_text = " ".join(filter(None, [claims_text, " ".join(para_chunks)]))

    return brand_name, " ".join(claims_text.split())


def classify_multi_claims(brand_name: str, extracted_text: str) -> List[Dict[str, Any]]:
    """Extracts and categorizes sustainability claims from product text."""
    if not extracted_text or not extracted_text.strip():
        return []

    sys_prompt = SystemMessage(
        content=(
            "You are a sustainability claim extractor. Analyze the product page text and extract "
            "concrete sustainability, ethical sourcing, ingredient, or packaging claims.\n"
            "Allowed categories:\n"
            "- 'B-CORP': B-Lab / Certified B Corporation mentions.\n"
            "- 'GOTS_ORGANIC': Organic textiles, GOTS, or organic ingredients/materials.\n"
            "- 'FSC_PACKAGING': FSC, recycled, refillable, or responsibly sourced packaging/paper.\n"
            "- 'VEGAN_PETA': Vegan, cruelty-free, or PETA/Leaping Bunny mentions.\n"
            "- 'GENERAL': Fair trade, toxin-free/safe ingredients, low-impact, or other eco claims.\n\n"
            "Return ONLY a JSON array of objects with keys 'category' and 'claim_snippet' (no markdown or prose).\n"
            "Example: [{\"category\": \"FSC_PACKAGING\", \"claim_snippet\": \"100% post-consumer recycled bottle\"}]"
        )
    )
    user_prompt = HumanMessage(
        content=f"Brand: {brand_name}\nPage Text:\n{extracted_text[:MAX_CLASSIFIER_CHARS]}"
    )

    try:
        response = _get_classifier_llm().invoke([sys_prompt, user_prompt])
        content = response.content if isinstance(response.content, str) else ""
        raw_items = repair_truncated_json(content.strip())
        normalized: List[Dict[str, Any]] = []
        for item in raw_items:
            cat = str(item.get("category", "")).strip().upper()
            snippet = str(item.get("claim_snippet") or item.get("claim") or "").strip()
            if snippet:
                normalized.append(
                    {
                        "category": cat if cat in VALID_CATEGORIES else "GENERAL",
                        "claim_snippet": snippet,
                        "claim": snippet,
                    }
                )
        return normalized
    except Exception as exc:
        print(f"Extraction Error: {exc}")
        return []


def _try_shopify_product_json(target_url: str) -> Optional[Tuple[str, str]]:
    """Checks standard Shopify /products/<handle>.js endpoint for structured product text."""
    parsed = urlparse(target_url)
    path = parsed.path or ""
    if "/products/" not in path:
        return None

    clean_path = path.split("?", 1)[0].rstrip("/")
    if clean_path.endswith(".js"):
        js_path = clean_path
    elif clean_path.endswith(".json"):
        js_path = clean_path[:-5] + ".js"
    else:
        js_path = f"{clean_path}.js"

    js_url = urlunparse((parsed.scheme, parsed.netloc, js_path, "", "", ""))
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
    }
    try:
        resp = requests.get(js_url, headers=headers, timeout=12)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, dict):
            return None

        title = str(data.get("title") or "").strip()
        vendor = str(data.get("vendor") or "").strip()
        body_html = str(data.get("body_html") or "")
        body_text = " ".join(BeautifulSoup(body_html, "html.parser").get_text(" ", strip=True).split())

        tags_raw = data.get("tags")
        tags_text = ""
        if isinstance(tags_raw, list):
            tags_text = ", ".join(str(t).strip() for t in tags_raw if str(t).strip())
        elif isinstance(tags_raw, str):
            tags_text = tags_raw.strip()

        parts = [
            p
            for p in [
                title,
                f"Tags: {tags_text}" if tags_text else "",
                body_text,
            ]
            if p
        ]
        combined = " | ".join(parts)
        if len(combined.strip()) < 25:
            return None

        brand_name = vendor or extract_brand_from_url(target_url)
        return brand_name, combined
    except Exception:
        return None


def _fetch_direct_html(target_url: str) -> Tuple[Optional[str], Optional[str]]:
    """Attempts a direct HTTPS fetch with standard headers as a fallback when proxy scraping fails."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        resp = requests.get(target_url, headers=headers, timeout=25)
        if resp.status_code != 200:
            return None, f"Direct HTTP Status {resp.status_code}"
        html_text = resp.text or ""
        if not html_text.strip():
            return None, "Empty HTML from direct fetch"
        if len(html_text.encode("utf-8", errors="ignore")) > MAX_HTML_BYTES:
            html_text = html_text[:MAX_HTML_BYTES]
        return html_text, None
    except Exception as exc:
        return None, f"Direct fetch failed: {exc}"


def scrape_product_url(target_url: str) -> Dict[str, Any]:
    """Fetches product text via Shopify .js endpoint when available, then ScraperAPI + direct HTML."""
    is_valid, reason = validate_target_url(target_url)
    if not is_valid:
        return {"error": f"Invalid or disallowed URL: {reason}"}

    cleaned_url = target_url.strip()

    shopify_hit = _try_shopify_product_json(cleaned_url)
    if shopify_hit is not None:
        brand_name, extracted_text = shopify_hit
        return {
            "brand_name": brand_name,
            "extracted_text": extracted_text,
        }

    api_key = os.getenv("SCRAPER_API_KEY")
    html_text: Optional[str] = None
    scraper_err: Optional[str] = None

    if api_key:
        payload = {
            "api_key": api_key,
            "url": cleaned_url,
            "render": "true",
            "premium": "true",
            "country_code": "us",
        }
        try:
            response = requests.get("https://api.scraperapi.com", params=payload, timeout=90)
            if response.status_code == 200 and (response.text or "").strip():
                html_text = response.text
                if len(html_text.encode("utf-8", errors="ignore")) > MAX_HTML_BYTES:
                    html_text = html_text[:MAX_HTML_BYTES]
            else:
                scraper_err = f"ScraperAPI Status {response.status_code}"
        except Exception as exc:
            scraper_err = f"Scraper request failed: {exc}"
    else:
        scraper_err = "Missing SCRAPER_API_KEY"

    if html_text is None:
        direct_html, direct_err = _fetch_direct_html(cleaned_url)
        if direct_html is not None:
            html_text = direct_html
        else:
            combined_err = f"{scraper_err}; {direct_err}" if scraper_err else (direct_err or "Scrape failed")
            return {"error": combined_err}

    brand_name, extracted_text = extract_text_with_surgeon(html_text, cleaned_url)
    return {
        "brand_name": brand_name,
        "extracted_text": extracted_text,
    }


def run_extraction_pipeline(url: str) -> Dict[str, Any]:
    """Runs URL validation, scraping, and claim extraction with explicit status reporting."""
    fallback_brand = extract_brand_from_url(url)
    scraped = scrape_product_url(url)

    if "error" in scraped:
        return {
            "error": scraped["error"],
            "extraction_status": "failed",
            "brand_name": fallback_brand,
            "claims_found": [],
            "raw_text_snapshot": "",
        }

    brand_name = scraped.get("brand_name") or fallback_brand
    extracted_text = scraped.get("extracted_text") or ""

    if not extracted_text.strip():
        return {
            "error": "No extractable product/sustainability text found on page.",
            "extraction_status": "partial",
            "brand_name": brand_name,
            "claims_found": [],
            "raw_text_snapshot": "",
        }

    all_claims = classify_multi_claims(brand_name, extracted_text)
    status = "success" if all_claims else "partial"

    return {
        "extraction_status": status,
        "brand_name": brand_name,
        "claims_found": all_claims,
        "raw_text_snapshot": extracted_text[:500],
    }