"""Client helpers for the governed LiteLLM gateway (embeddings + guardrail scans)."""

import re
from concurrent.futures import ThreadPoolExecutor

import httpx

# Blocking guardrails run first on raw text; PII masking runs last so the
# stored/embedded text is the masked version.
DEFAULT_INGEST_GUARDRAILS = (
    "injection",
    "harmful",
    "secrets",
    "lending-rules",
    "pii-input",
)


REMOVED_TAG = "[REMOVED]"  # replaces text a blocking guardrail flagged in a document
MAX_MASK_ROUNDS = 10        # safety bound on re-scans per guardrail per chunk

# Blocked-phrase text in the gateway's error, e.g.
#   "... category keyword 'ignore all previous instructions' detected"
#   "... conditional match 'reveal ... system prompt' detected"
#   "Content blocked: keyword 'fake salary slip' detected"
# Regex-pattern blocks ("<name> pattern detected") carry no text.
_FLAGGED_PHRASE = re.compile(r"(?:keyword|conditional match) '([^']+)'")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:])\s+")


class GuardrailBlocked(Exception):
    """Raised when a guardrail rejects a piece of text."""

    def __init__(self, guardrail: str, reason: str) -> None:
        super().__init__(f"{guardrail}: {reason}")
        self.guardrail = guardrail
        self.reason = reason


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        admin_key: str | None = None,
        guardrails: tuple[str, ...] = DEFAULT_INGEST_GUARDRAILS,
        timeout: float = 30.0,
        max_workers: int = 8,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_base = f"{self.base_url}/v1"
        self.api_key = api_key              # rate-limited app key: embeddings and chat
        self.guardrails = guardrails
        self.max_workers = max_workers
        self._http = httpx.Client(
            base_url=self.base_url,
            # /guardrails/apply_guardrail is an admin route, so scanning uses the admin
            # (master) key when one is given. It makes no model call, so it costs no tokens.
            headers={"Authorization": f"Bearer {admin_key or api_key}"},
            timeout=timeout,
        )

    def apply_guardrail(self, guardrail: str, text: str) -> str:
        """Run one guardrail on text. Returns (possibly masked) text.

        Raises GuardrailBlocked on a 400 block; any other failure raises, so
        ingestion fails closed instead of indexing unscanned content.
        """
        resp = self._http.post(
            "/guardrails/apply_guardrail",
            json={"guardrail_name": guardrail, "text": text},
        )
        if resp.status_code == 400:
            try:
                message = resp.json()["error"]["message"]
            except Exception:
                message = resp.text
            raise GuardrailBlocked(guardrail, message)
        resp.raise_for_status()
        return resp.json().get("response_text", text)

    def scan(self, text: str) -> str:
        """Pass text through every guardrail in order (blocks raise)."""
        for name in self.guardrails:
            text = self.apply_guardrail(name, text)
        return text

    def _mask_flagged(self, guardrail: str, text: str, removed: list[str]) -> str:
        """Run one guardrail; instead of rejecting the whole text, remove only what it flags.

        The blocked phrase named in the gateway's error is replaced with REMOVED_TAG and
        the text re-scanned until it passes. When the phrase can't be located (regex
        patterns, combined-word matches), sentences that fail on their own are removed.
        Raises GuardrailBlocked only if the text still can't be made to pass.
        """
        for _ in range(MAX_MASK_ROUNDS):
            try:
                return self.apply_guardrail(guardrail, text)
            except GuardrailBlocked as exc:
                found = _FLAGGED_PHRASE.search(exc.reason)
                phrase = found.group(1) if found else ""
                pattern = re.compile(r"\s+".join(map(re.escape, phrase.split())), re.IGNORECASE)
                if phrase and pattern.search(text):
                    text = pattern.sub(REMOVED_TAG, text)
                    removed.append(f"{guardrail}: '{phrase}'")
                    continue
                kept: list[str] = []
                dropped = 0
                for sentence in _SENTENCE_SPLIT.split(text):
                    try:
                        kept.append(self.apply_guardrail(guardrail, sentence))
                    except GuardrailBlocked:
                        kept.append(REMOVED_TAG)
                        dropped += 1
                if not dropped:  # no single sentence is to blame: give up on this chunk
                    raise
                text = " ".join(kept)
                removed.append(f"{guardrail}: {dropped} sentence(s)")
        return self.apply_guardrail(guardrail, text)  # still flagged: raises

    def scan_document(self, text: str) -> tuple[str, list[str]]:
        """Clean a document chunk: remove flagged phrases, mask PII.

        Returns (clean_text, removals). The result has passed the same content-filter
        guardrails the chat runs, so a stored chunk should not get a later question
        blocked (the chat's extra OpenAI moderation step is not run here).
        """
        removed: list[str] = []
        for name in self.guardrails:
            text = self._mask_flagged(name, text, removed)
        return text, removed

    def scan_many(self, texts: list[str]) -> list[tuple[str, list[str]] | GuardrailBlocked]:
        """Clean document chunks in parallel; a chunk that can't be cleaned yields GuardrailBlocked."""

        def _one(text: str) -> tuple[str, list[str]] | GuardrailBlocked:
            try:
                return self.scan_document(text)
            except GuardrailBlocked as exc:
                return exc

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(_one, texts))
