"""Client for the public Hugging Face Hub. The only module that talks to the network.

Every call has a timeout and returns a value or a Failure. Nothing here raises
for a network or HTTP problem.
"""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

HUB = "https://huggingface.co"
USER_AGENT = "hf-model-crawler/1"
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT_SECONDS = 120


@dataclass(frozen=True)
class Failure:
    code: str


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: dict


class _SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """File downloads redirect to a CDN. The token must not follow them there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(HUB).netloc:
            new.remove_header("Authorization")
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def _default_open(request, timeout):
    opener = urllib.request.build_opener(_SameHostAuthRedirect())
    return opener.open(request, timeout=timeout)


class HfClient:
    def __init__(self, token=None, timeout=30, min_interval=0.05, retries=4,
                 open_url=_default_open, sleep=time.sleep, clock=time.monotonic):
        self._token = token
        self._timeout = timeout
        self._min_interval = min_interval
        self._retries = retries
        self._open = open_url
        self._sleep = sleep
        self._clock = clock
        self._last_call = None
        self._pace_lock = threading.Lock()
        self.request_count = 0

    def get_json(self, path, params=None):
        """GET an API path. Returns (data, headers) or a Failure."""
        return self.get_json_url(api_url(path, params))

    def get_json_url(self, url):
        if not url.startswith(HUB + "/api/"):
            return Failure("bad_url")
        response = self._request(url, {})
        if isinstance(response, Failure):
            return response
        try:
            return json.loads(response.body), response.headers
        except ValueError:
            return Failure("bad_json")

    def get_file_range(self, repo_id, revision, path, start, end):
        """Bytes start..end (inclusive) of one file at one revision, or a Failure."""
        quoted = urllib.parse.quote(path)
        url = f"{HUB}/{repo_id}/resolve/{revision}/{quoted}"
        wanted = end - start + 1
        response = self._request(url, {"Range": f"bytes={start}-{end}"}, max_bytes=wanted)
        if isinstance(response, Failure):
            return response
        if response.status == 200 and start > 0:
            return Failure("range_unsupported")
        return response.body

    def _request(self, url, headers, max_bytes=None):
        headers = {"User-Agent": USER_AGENT, **headers}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        failure = Failure("network")
        for attempt in range(self._retries):
            self._pace()
            self.request_count += 1
            try:
                request = urllib.request.Request(url, headers=headers)
                with self._open(request, self._timeout) as raw:
                    body = raw.read(max_bytes) if max_bytes is not None else raw.read()
                    return Response(raw.status, body, {k.lower(): v for k, v in raw.headers.items()})
            except urllib.error.HTTPError as error:
                failure = Failure(f"http_{error.code}")
                if error.code not in RETRY_STATUSES:
                    return failure
                self._sleep(_retry_wait(error.headers.get("Retry-After"), attempt))
            except TimeoutError:
                failure = Failure("timeout")
                self._sleep(2 ** attempt)
            except (urllib.error.URLError, OSError):
                failure = Failure("network")
                self._sleep(2 ** attempt)
        return failure

    def _pace(self):
        """Space out request starts. Shared by all worker threads."""
        with self._pace_lock:
            now = self._clock()
            if self._last_call is not None:
                wait = self._min_interval - (now - self._last_call)
                if wait > 0:
                    self._sleep(wait)
            self._last_call = self._clock()


def api_url(path, params=None):
    """Full URL for an API path. `params` is a dict or a list of (name, value) pairs."""
    url = f"{HUB}/api/{path}"
    return url + "?" + urllib.parse.urlencode(params, doseq=True) if params else url


def _retry_wait(retry_after, attempt):
    try:
        seconds = float(retry_after)
    except (TypeError, ValueError):
        seconds = 5 * 2 ** attempt
    return min(max(seconds, 1), MAX_RETRY_WAIT_SECONDS)


def next_page_url(headers):
    """The rel="next" URL from a Link header, or None."""
    for part in headers.get("link", "").split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None
