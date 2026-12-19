import requests
from pydantic import ValidationError

from .models import SearchPolicy, Source


class SearXNG:
    """Query a trusted SearXNG JSON endpoint. Never fetch result URLs."""

    def __init__(self, endpoint: str, timeout: float = 10):
        self.endpoint = endpoint
        self.timeout = timeout

    def __call__(self, topic: str, policy: SearchPolicy):
        if not policy.enabled:
            return ()
        scope = " OR ".join("site:" + d for d in policy.domains)
        query = f"{topic} ({scope})" if scope else topic
        response = requests.get(
            self.endpoint,
            params={"q": query, "format": "json"},
            timeout=self.timeout,
            allow_redirects=False,
        )
        response.raise_for_status()
        sources = []
        for item in response.json()["results"]:
            try:
                source = Source(
                    url=item["url"],
                    title=item["title"][:250],
                    snippet=(item.get("content") or "")[:1000].strip() or "No snippet",
                )
            except (ValidationError, KeyError, TypeError):
                continue
            host = source.url.host.rstrip(".")
            if policy.domains and not any(
                host == d or host.endswith("." + d) for d in policy.domains
            ):
                continue
            if (
                source.url.username
                or source.url.password
                or any(s.url == source.url for s in sources)
            ):
                continue
            sources.append(source)
            if len(sources) == policy.limit:
                break
        return tuple(sources)
