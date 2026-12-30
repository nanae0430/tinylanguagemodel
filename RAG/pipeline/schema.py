from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    start_char: int
    end_char: int
    text: str
    metadata: dict = field(default_factory=dict)
