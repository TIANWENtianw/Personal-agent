import logging
import math
import re
import sys
import unicodedata
from array import array
from collections import Counter
from hashlib import blake2b

import httpx

from personal_agent.config import Settings

CJK = "\u3400-\u9fff\uf900-\ufaff"
TERMS = re.compile(rf"[{CJK}]+|[^\W_{CJK}]+")
QUESTION_WORDS = re.compile(
    r"请问|请帮我|帮我|查一下|看一下|能不能|可不可以|有没有|什么时候|"
    r"哪一家|怎么|如何|为什么|什么|哪些|多少|分别|的时候|怎么办|"
    r"我们|我|你|的|了|吗|呢|吧|是|在|和|与"
)
ENGLISH_STOP = re.compile(r"\b(?:a|an|and|are|do|how|is|of|or|please|the|to|what|why)\b")
LOGGER = logging.getLogger(__name__)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def clean_query(text: str) -> str:
    text = QUESTION_WORDS.sub(" ", normalize(text))
    return ENGLISH_STOP.sub(" ", text)


def lexical_features(text: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    weights = {}
    for term in TERMS.findall(clean_query(text)):
        if not ("\u3400" <= term[0] <= "\u9fff" or "\uf900" <= term[0] <= "\ufaff"):
            counts[term] += 1
            weights[term] = 1.0
            continue
        for size, weight in ((1, 0.35), (2, 1.0), (3, 1.2)):
            for start in range(len(term) - size + 1):
                gram = term[start : start + size]
                counts[gram] += 1
                weights[gram] = weight
    return {term: weights[term] * (1 + math.log(count)) for term, count in counts.items()}


def unit_vector(values) -> array:
    norm = math.hypot(*values)
    return array("f", (value / norm for value in values)) if norm else array("f", values)


def project_features(features: dict[str, float], dims: int) -> array:
    vector = [0.0] * dims
    for feature, weight in features.items():
        digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
        hashed = int.from_bytes(digest, "little")
        index = (hashed >> 1) % dims
        vector[index] += weight if hashed & 1 else -weight
    return unit_vector(vector)


def local_embed(text: str, dims: int = 512) -> array:
    return project_features(lexical_features(text), dims)


def pack_vector(vec: array) -> bytes:
    floats = array("f", vec)
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


def unpack_vector(blob: bytes) -> array:
    floats = array("f")
    floats.frombytes(blob)
    if sys.byteorder != "little":
        floats.byteswap()
    return floats


def cosine_similarity(a: array, b: array) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


class Embedder:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport
        self.dims = settings.embedding_dimensions

    @property
    def local_backend_id(self) -> str:
        return f"local-hash-v1:{self.dims}"

    @property
    def backend_id(self) -> str:
        model = self.settings.embedding_model
        return f"api:{model}" if model else self.local_backend_id

    def embed_texts(self, texts: list[str]) -> tuple[str, list[array]]:
        if not texts:
            return self.backend_id, []
        if self.settings.embedding_model:
            try:
                return self.backend_id, self._remote(texts)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError) as exc:
                LOGGER.warning(
                    "Embedding API unavailable (%s); using local vectors.", type(exc).__name__
                )
        return self.local_backend_id, [local_embed(text, self.dims) for text in texts]

    def _remote(self, texts: list[str]) -> list[array]:
        settings = self.settings
        base_url = settings.embedding_base_url or settings.llm_base_url
        key = (
            settings.embedding_api_key.get_secret_value() or settings.llm_api_key.get_secret_value()
        )
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        vectors = []
        with httpx.Client(
            timeout=min(settings.llm_timeout, 15.0), transport=self.transport
        ) as client:
            for start in range(0, len(texts), 64):
                batch = texts[start : start + 64]
                response = client.post(
                    base_url.rstrip("/") + "/embeddings",
                    headers=headers,
                    json={"model": settings.embedding_model, "input": batch},
                )
                response.raise_for_status()
                vectors.extend(self._parse_batch(response.json(), len(batch)))
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("Inconsistent embedding dimensions.")
        return vectors

    @staticmethod
    def _parse_batch(payload: dict, count: int) -> list[array]:
        rows = payload["data"]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("Unexpected embedding result count.")
        ordered = {}
        for position, item in enumerate(rows):
            if not isinstance(item, dict):
                raise ValueError("Unexpected embedding entry.")
            index = item.get("index", position)
            values = item["embedding"]
            if (
                type(index) is not int
                or not 0 <= index < count
                or index in ordered
                or not isinstance(values, list)
                or not values
                or any(
                    type(value) not in (int, float) or not math.isfinite(value) for value in values
                )
            ):
                raise ValueError("Invalid embedding entry.")
            scale = max(map(abs, values)) or 1
            ordered[index] = unit_vector([value / scale for value in values])
        return [ordered[index] for index in range(count)]
