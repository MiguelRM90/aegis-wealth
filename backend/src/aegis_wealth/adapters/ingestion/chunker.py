"""Structure-aware PRIIPs KID chunker with Contextual Header Injection."""

from __future__ import annotations

from aegis_wealth.application.ports import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    EmbeddingPort,
    ParsedKidDocument,
    ParsedKidSection,
)
from aegis_wealth.domain.value_objects import Currency


def _build_contextual_header(
    *,
    document: ParsedKidDocument,
    section: ParsedKidSection,
    currency: Currency,
    distribution_policy: DistributionPolicy | None,
) -> str:
    policy_label = distribution_policy.value if distribution_policy is not None else "N/A"
    return (
        f"[ISIN: {document.isin.value} | Producto: {document.product_name} | "
        f"Divisa: {currency.value} | Política: {policy_label} | "
        f"Sección: {section.heading}]"
    )


def _split_section_blocks(section: ParsedKidSection, max_body_chars: int) -> list[str]:
    """Split a section into atomic paragraph and table blocks without breaking tables."""
    atomic_blocks: list[str] = []
    for paragraph in section.text.split("\n\n"):
        stripped = paragraph.strip()
        if stripped:
            atomic_blocks.append(stripped)

    for table in section.tables:
        if table.markdown.strip():
            atomic_blocks.append(table.markdown.strip())

    if not atomic_blocks:
        return []

    grouped_bodies: list[str] = []
    current_group: list[str] = []
    current_len = 0

    for block in atomic_blocks:
        block_len = len(block)
        separator_len = 2 if current_group else 0
        if current_group and (current_len + separator_len + block_len > max_body_chars):
            grouped_bodies.append("\n\n".join(current_group))
            current_group = [block]
            current_len = block_len
        else:
            current_group.append(block)
            current_len += separator_len + block_len

    if current_group:
        grouped_bodies.append("\n\n".join(current_group))

    return grouped_bodies


def chunk_kid_document(
    *,
    document: ParsedKidDocument,
    embedding_port: EmbeddingPort,
    currency: Currency = Currency.EUR,
    distribution_policy: DistributionPolicy | None = None,
    max_chunk_chars: int = 1200,
) -> tuple[DocumentChunk, ...]:
    """Chunk a `ParsedKidDocument` preserving section hierarchy, tables, and metadata."""
    if max_chunk_chars < 200:
        raise ValueError("max_chunk_chars must be at least 200 characters.")

    pending_chunks: list[tuple[str, str, ChunkMetadata]] = []

    for section in document.sections:
        header = _build_contextual_header(
            document=document,
            section=section,
            currency=currency,
            distribution_policy=distribution_policy,
        )
        max_body = max(100, max_chunk_chars - len(header) - 2)
        bodies = _split_section_blocks(section, max_body_chars=max_body)

        for part_idx, body in enumerate(bodies, start=1):
            chunk_id = f"{document.document_id}:{section.section_id}:{part_idx}"
            full_content = f"{header}\n{body}"
            metadata = ChunkMetadata(
                isin=document.isin,
                document_id=document.document_id,
                section_id=section.section_id,
                section_heading=section.heading,
                page_number=section.page_number,
                currency=currency,
                distribution_policy=distribution_policy,
            )
            pending_chunks.append((chunk_id, full_content, metadata))

    if not pending_chunks:
        return ()

    texts = [item[1] for item in pending_chunks]
    embeddings = embedding_port.embed_documents(texts)

    return tuple(
        DocumentChunk(
            chunk_id=chunk_id,
            content=content,
            metadata=metadata,
            embedding=embedding,
        )
        for (chunk_id, content, metadata), embedding in zip(pending_chunks, embeddings, strict=True)
    )
