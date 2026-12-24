"""HTTP helper with retries/backoff and clear error types."""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    """Raised when an external API cannot be reached or returns bad data."""


def get_json(url: str, params: dict[str, Any] | None = None, *, retries: int = 3,
             backoff: float = 1.5, timeout: float = 30.0, session=None) -> dict:
    """GET ``url`` and return decoded JSON, retrying transient failures.

    Retries on connection errors, timeouts, HTTP 429 and 5xx. Other 4xx
    responses fail immediately. Raises ``IngestionError`` on final failure.
    """
    http = session or requests
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = http.get(url, params=params, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            try:
                return resp.json()
            except ValueError as exc:
                raise IngestionError(f"Non-JSON response from {url}") from exc
        except IngestionError:
            raise
        except requests.HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            last_exc = exc
            if status is not None and 400 <= status < 500 and status != 429:
                raise IngestionError(f"HTTP {status} from {url}") from exc
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
        logger.warning("Request to %s failed (attempt %d/%d): %s", url, attempt, retries, last_exc)
        if attempt < retries:
            time.sleep(backoff ** attempt)
    raise IngestionError(f"Failed to fetch {url} after {retries} attempts: {last_exc}") from last_exc
