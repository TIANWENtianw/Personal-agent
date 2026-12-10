import ipaddress
import socket
from typing import Annotated
from urllib.parse import parse_qs, urljoin, urlsplit
from xml.etree import ElementTree

import httpx
from anyio import fail_after, getaddrinfo
from bs4 import BeautifulSoup
from pydantic import Field

from personal_agent.config import Settings

from .registry import ToolRegistry

MAX_PAGE = 1_500_000
GLOBAL_IPV6 = ipaddress.ip_network("2000::/3")
UA = "Mozilla/5.0 (compatible; PersonalAgent/0.2; +https://github.com/TIANWENtianw/Personal-agent)"
REDIRECTS = {301, 302, 303, 307, 308}


def public_url(value: str) -> httpx.URL:
    try:
        url = httpx.URL(value)
        parts = urlsplit(value)
        if (
            len(value) > 2048
            or "\\" in value
            or any(ord(char) < 32 for char in value)
            or url.scheme not in {"http", "https"}
            or not url.host
            or parts.username is not None
            or (parts.port is not None and parts.port != {"https": 443, "http": 80}[url.scheme])
        ):
            raise ValueError()
        return url.copy_with(fragment=None)
    except (httpx.InvalidURL, ValueError, KeyError) as exc:
        raise ValueError("仅支持使用标准端口的公开 HTTP(S) 网页 URL。") from exc


async def cloudflare_addresses(host: str) -> list[str]:
    if "." not in host or host.rstrip(".").endswith(
        (
            ".localhost",
            ".local",
            ".internal",
            ".home.arpa",
            ".test",
            ".invalid",
            ".onion",
            ".example",
        )
    ):
        raise ValueError("网页域名须为公开的 DNS 名称。")
    async with httpx.AsyncClient(timeout=4, follow_redirects=False) as client:
        for query_type, field in (("A", 1), ("AAAA", 28)):
            response = await client.get(
                "https://cloudflare-dns.com/dns-query",
                headers={"Accept": "application/dns-json"},
                params={"name": host, "type": query_type},
            )
            response.raise_for_status()
            records = response.json().get("Answer", [])
            if addresses := [record["data"] for record in records if record["type"] == field]:
                return addresses
    return []


async def public_address(url: httpx.URL, resolver: str = "system") -> str:
    port = 443 if url.scheme == "https" else 80
    if "%" in url.host:
        raise ValueError("URL 地址无效。")
    try:
        literal = ipaddress.ip_address(url.host)
    except ValueError:
        literal = None
    if literal:
        addresses = [literal]
    else:
        try:
            if resolver == "cloudflare":
                resolved = await cloudflare_addresses(url.raw_host.decode("ascii"))
            else:
                rows = await getaddrinfo(url.raw_host, port, type=socket.SOCK_STREAM)
                resolved = [row[4][0] for row in rows]
            addresses = [ipaddress.ip_address(address) for address in resolved]
        except (OSError, httpx.HTTPError, KeyError, ValueError) as exc:
            raise ValueError("网页域名无法解析。") from exc
    for address in addresses:
        if (
            not address.is_global
            or address.is_multicast
            or (
                address.version == 6
                and (address not in GLOBAL_IPV6 or address.sixtofour or address.teredo)
            )
        ):
            raise ValueError("只允许访问公开网络地址。")
    if not addresses:
        raise ValueError("网页域名无法解析。")
    return str(min(addresses, key=lambda item: item.version))


async def fetch_page(value: str, resolver: str = "system") -> dict:
    url = public_url(value)
    try:
        with fail_after(20):
            # A fresh connection on each hop pins DNS and retains the original TLS server name.
            for _ in range(5):
                address = await public_address(url, resolver)
                headers = {
                    "Host": url.netloc.decode("ascii"),
                    "User-Agent": UA,
                    "Accept-Encoding": "identity",
                }
                async with (
                    httpx.AsyncClient(timeout=8, trust_env=False) as client,
                    client.stream(
                        "GET",
                        url.copy_with(host=address),
                        headers=headers,
                        extensions={"sni_hostname": url.raw_host.decode("ascii")},
                    ) as response,
                ):
                    if response.status_code in REDIRECTS:
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError("网页重定向缺少目标地址。")
                        url = public_url(urljoin(str(url), location))
                        continue
                    response.raise_for_status()
                    media_type = response.headers.get("content-type", "").split(";")[0].lower()
                    if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        raise ValueError("目标返回的内容不是 HTML 或纯文本。")
                    if response.headers.get("content-encoding", "identity") != "identity":
                        raise ValueError("目标返回了不支持的压缩编码。")
                    content = bytearray()
                    async for chunk in response.aiter_raw():
                        content.extend(chunk[: MAX_PAGE - len(content)])
                        if len(content) >= MAX_PAGE:
                            break
                    title, text = extract_text(
                        bytes(content), media_type, response.charset_encoding
                    )
                    return {
                        "url": str(url),
                        "title": title,
                        "text": text[:12000],
                        "truncated": len(text) > 12000 or len(content) == MAX_PAGE,
                    }
    except (httpx.HTTPError, TimeoutError) as exc:
        raise ValueError("网页访问失败或超时。") from exc
    raise ValueError("网页重定向次数过多。")


def extract_text(content: bytes, media_type: str, encoding: str | None) -> tuple[str, str]:
    if media_type == "text/plain":
        return "", content.decode(encoding or "utf-8", errors="replace").strip()
    soup = BeautifulSoup(content, "html.parser", from_encoding=encoding)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for element in soup.select("script,style,template,noscript,nav,footer,aside,form,[hidden]"):
        element.decompose()
    main = soup.select_one("article,main,[role=main]") or soup.body or soup
    return title[:300], "\n".join(main.stripped_strings)


def result(title, url, snippet) -> dict | None:
    try:
        valid = public_url(url)
    except (ValueError, TypeError):
        return None
    return {"title": str(title)[:250], "url": str(valid), "snippet": str(snippet)[:600]}


def duckduckgo_results(content: bytes) -> list[dict]:
    soup = BeautifulSoup(content, "html.parser")
    results = []
    for item in soup.select(".result"):
        link = item.select_one(".result__a[href]")
        if not link:
            continue
        snippet = item.select_one(".result__snippet")
        raw = urljoin("https://duckduckgo.com", link["href"])
        url = parse_qs(urlsplit(raw).query).get("uddg", [raw])[0]
        match = result(
            link.get_text(" ", strip=True),
            url,
            snippet.get_text(" ", strip=True) if snippet else "",
        )
        if match:
            results.append(match)
    return results


async def free_search(client: httpx.AsyncClient, query: str, fallback: bool) -> tuple[str, list]:
    try:
        response = await client.get(
            "https://html.duckduckgo.com/html/", params={"q": query}, headers={"User-Agent": UA}
        )
        response.raise_for_status()
        if b"anomaly-modal" in response.content:
            raise ValueError("DuckDuckGo 暂时要求验证。")
        return "duckduckgo", duckduckgo_results(response.content)
    except (httpx.HTTPError, ValueError):
        if not fallback:
            raise
    response = await client.get(
        "https://www.bing.com/search",
        params={"q": query, "format": "rss"},
        headers={"User-Agent": UA},
    )
    response.raise_for_status()
    if len(response.content) > MAX_PAGE or b"<!DOCTYPE" in response.content.upper():
        raise ValueError("搜索结果的 RSS 格式无效。")
    try:
        feed = ElementTree.fromstring(response.content)
    except ElementTree.ParseError as exc:
        raise ValueError("搜索服务暂时未返回有效的 RSS。") from exc
    return "bing", [
        result(item.findtext("title"), item.findtext("link"), item.findtext("description"))
        for item in feed.findall("./channel/item")
        if item.findtext("link")
    ]


class WebTools:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def web_search(
        self,
        query: Annotated[str, Field(min_length=1, max_length=300)],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> dict:
        """搜索公开网页，返回标题、链接和摘要。仅在用户需要联网资料时使用。"""
        provider = self.settings.search_provider
        tavily = self.settings.tavily_api_key.get_secret_value()
        serper = self.settings.serper_api_key.get_secret_value()
        if provider == "auto":
            provider = "tavily" if tavily else "serper" if serper else "duckduckgo"
        try:
            with fail_after(18):
                async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
                    if provider == "tavily":
                        response = await client.post(
                            "https://api.tavily.com/search",
                            headers={"Authorization": f"Bearer {tavily}"},
                            json={"query": query, "max_results": limit},
                        )
                        response.raise_for_status()
                        items = [
                            result(row["title"], row["url"], row.get("content", ""))
                            for row in response.json().get("results", [])
                        ]
                    elif provider == "serper":
                        response = await client.post(
                            "https://google.serper.dev/search",
                            headers={"X-API-KEY": serper},
                            json={"q": query, "num": limit},
                        )
                        response.raise_for_status()
                        items = [
                            result(row["title"], row["link"], row.get("snippet", ""))
                            for row in response.json().get("organic", [])
                        ]
                    else:
                        provider, items = await free_search(
                            client, query, self.settings.search_provider == "auto"
                        )
        except (httpx.HTTPError, TimeoutError, KeyError) as exc:
            raise ValueError(f"{provider} 搜索服务暂时不可用。") from exc
        return {"provider": provider, "results": [item for item in items if item][:limit]}

    async def fetch_webpage(self, url: str) -> dict:
        """读取公开 URL 的网页正文，并返回页面标题和实际 URL。"""
        return await fetch_page(url, self.settings.web_public_dns)

    def register(self, registry: ToolRegistry) -> None:
        registry.tool(self.web_search, parallel=True)
        registry.tool(self.fetch_webpage, parallel=True)
