"""Multimodal Ingestion — owns the image lifecycle of the Cat.

This plugin centralizes every image concern that MyCAT historically kept in the
core ``RabbitHole``, ``StrayCat`` and ``routes/file_manager``:

- ingestion: extracts the images produced by multimodal parsers before chunking
  (``rabbithole_collects_document_images``) and builds the stored image points
  (``rabbithole_stores_image_points``) — embed via ``embed_images``, save as
  files via ``save_file``, points with ``image=True`` / ``image_file`` metadata.
- deletion: cascade-removes the extracted-image files when a source file is
  deleted (``before_file_manager_file_delete``), before its memory points go.
- recall: attaches the recalled multimodal images to the agentic workflow task
  (``before_agentic_workflow``) as full ``image_url`` content parts, so a
  vision-capable LLM can see them.

With this plugin disabled the core returns to upstream parity: no image
collection, no image points, no image-file cascade, no image recall.

Dual-engine contract (core CAT engine + efficient-ingestion engine)
-------------------------------------------------------------------
The image lifecycle is usable identically by both ingestion engines behind the
same hook-driven contract; the pure helpers in
``cat.plugins.cat_multimodal_ingestion.ingestion`` are the stable import
surface:

- ``collect_document_images`` / ``strip_image_payload`` — extraction,
- ``image_file_name`` — deterministic image file naming,
- ``delete_source_image_files`` — deletion cascade,
- ``is_multimodal_embedder_active`` — multimodal-embedder detection,
- ``build_image_points`` — image-point building (bivalent, see below).

Gate-in-callers rule: the pure functions never gate. The core hook
(``rabbithole_collects_document_images``) gates extraction on
``is_multimodal_embedder_active`` but always strips the parser payload; the
efficient-ingestion engine extracts always and defers the decision to its
``embedding`` phase.

Bivalent ``build_image_points`` semantics: ``vectors="embed"|"empty"`` (embed
the images vs build payload-only points with ``vector={}`` for a later
``embedding`` phase) and ``on_embed_failure="drop"|"keep_empty"`` (drop a
failed embed entirely vs keep it payload-only for a retry). The core hook pins
the core-path semantics explicitly: ``vectors="embed", on_embed_failure="drop"``.
"""

import asyncio
import base64
import binascii
import json
import mimetypes
import os
from typing import Any

from cat import hook
from cat.log import log
from cat.looking_glass.models import AgenticWorkflowTask
from cat.rabbit_hole.chunks import FOLDER, owner_folder, source_id
from cat.rabbit_hole.diagnosis import Finding
from cat.rabbit_hole.phases import IngestionSource
from cat.services.factory.embedder import embedding_size
from cat.services.memory.models import PointStruct, VectorMemoryType

from .ingestion import (
    build_image_points,
    collect_document_images,
    delete_source_image_files,
    delete_source_storage_images,
    image_file_name,
    is_multimodal_embedder_active,
    strip_image_payload,
)
from .recall import build_recalled_images


@hook(priority=0)
async def before_file_manager_file_delete(filename: str, scope: str, cat) -> None:
    """Cascade-remove the extracted-image files of a deleted source.

    Fired by the DELETE /file_manager single-file route right after the source
    file is removed from storage and BEFORE its memory points are deleted (the
    point metadata still records the image file names). Derives the collection
    (declarative/episodic) and the storage path from the deletion scope
    ("agent" or a chat id), then removes the image files of the source.
    """
    chat_id = None if scope == "agent" else scope
    collection_id = str(VectorMemoryType.DECLARATIVE if chat_id is None else VectorMemoryType.EPISODIC)
    path = cat.agent_key
    if chat_id:
        path = os.path.join(path, chat_id)
    await delete_source_image_files(cat, collection_id, path, filename)


@hook(priority=0)
async def rabbithole_deletes_source_images(source: str, chat_id: str | None, cat) -> None:
    """Remove the saved image files extracted for a source when its parsing artifacts are deleted.

    Fired by the core ``delete_parsing_chunking`` (a reindex from a phase or a full
    deletion): the images are extracted in that phase, so its delete owns them.
    Removes the files referenced by any remaining image points (``delete_source_image_files``)
    and then scans the agent/chat storage for orphaned derived image files matching the
    source's naming pattern, so files are removed even when the points were already purged.
    """
    collection_id = str(VectorMemoryType.DECLARATIVE if chat_id is None else VectorMemoryType.EPISODIC)
    path = cat.agent_key if chat_id is None else os.path.join(cat.agent_key, chat_id)
    try:
        await delete_source_image_files(cat, collection_id, path, source)
    except Exception as e:  # noqa: BLE001 - file cleanup must still scan the storage
        log.warning(f"Cannot remove the image points files of {source}: {e}")
    try:
        await delete_source_storage_images(cat, path, source)
    except Exception as e:  # noqa: BLE001 - cleanup must never break the deletion
        log.warning(f"Cannot scan the storage for the image files of {source}: {e}")


@hook(priority=0)
async def rabbithole_collects_document_images(images: list[dict], docs, cat) -> list[dict]:
    """Extract the images produced by multimodal parsers from the parsed docs.

    Runs BEFORE chunking (chunkers may drop the ``image_base64`` metadata).
    Collects one entry per extracted image when the active embedder is
    multimodal, and ALWAYS strips the transient payload from the docs so it can
    never reach the chunk metadata or the vector DB. Returns the collected
    images, or the incoming ``images`` unchanged when the embedder is not
    multimodal.

    This is the gate-in-callers rule in action: the core path gates extraction
    on ``is_multimodal_embedder_active`` here, while the efficient-ingestion
    engine extracts always and defers the decision to its ``embedding`` phase.
    The strip is not gated: it runs for every parsed doc, whatever the embedder.
    """
    if not docs:
        return images
    if not await is_multimodal_embedder_active(cat):
        strip_image_payload(docs)
        return images
    extracted = collect_document_images(docs)
    strip_image_payload(docs)
    return extracted


@hook(priority=0)
async def rabbithole_stores_image_points(
    image_points: list[PointStruct],
    images: list[dict],
    source: str,
    source_bytes: bytes | None,
    metadata: dict | None,
    file_hash: str | None,
    chat_id: str | None,
    cat,
) -> list[PointStruct]:
    """Build the image points stored alongside the source's text chunks.

    Embeds the images via ``embed_images``, saves them as files and returns the
    ``PointStruct`` list; the core appends them to the same collection.

    Pins the core-path semantics of the bivalent ``build_image_points``
    explicitly: ``vectors="embed"`` (real embedding) and
    ``on_embed_failure="drop"`` (a failed embed is dropped entirely). The
    efficient-ingestion engine calls the same helper with
    ``vectors="empty"`` / ``on_embed_failure="keep_empty"`` for its
    ``parsing_chunking`` / ``embedding`` phases (see the module docstring).
    """
    return await build_image_points(
        cat, images, source, source_bytes, metadata, file_hash, chat_id,
        vectors="embed", on_embed_failure="drop",
    )


@hook(priority=0)
async def before_agentic_workflow(task: AgenticWorkflowTask, cat) -> AgenticWorkflowTask:
    """Attach the recalled multimodal images to the agentic workflow task.

    Fired by ``StrayCat.__call__`` right before ``agentic_workflow.run``: when
    the active embedder is multimodal and the LLM is vision-capable, the
    recalled image points become full ``image_url`` content parts on
    ``task.images``. Duck-typed guard: only chat turns (the caller has a
    working memory) are considered.
    """
    if hasattr(cat, "working_memory"):
        embedder = await cat.embedder()
        task.images = await build_recalled_images(cat, embedder)
    return task


def _has_image_payload(value: Any) -> bool:
    """Whether ``value`` contains an ``image_base64`` key at any depth."""
    if isinstance(value, dict):
        if "image_base64" in value:
            return True
        return any(_has_image_payload(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_image_payload(item) for item in value)
    return False


async def _read_image_entries(cat, source: IngestionSource) -> list[dict] | None:
    """Read the ``images`` entries of the stored ``.rabbithole/<sha>.json`` payload.

    Returns ``None`` when the payload is absent; never calls ``read_chunks``.
    The image bytes (``.imgN`` files and any ``image_base64`` entry) are read
    separately by the integrity checks.
    """
    folder = owner_folder(source.agent_id, source.chat_id)
    path = os.path.join(FOLDER, f"{source_id(source.name)}.json")
    raw = await asyncio.to_thread(cat.file_manager.read_file, path, folder)
    if raw is None:
        return None
    payload = json.loads(raw)
    return list(payload.get("images") or [])


async def _image_points(cat, source: IngestionSource) -> list[Any]:
    """Read the source's image points from its collection, with their vectors."""
    collection = str(
        VectorMemoryType.DECLARATIVE
        if source.chat_id is None
        else VectorMemoryType.EPISODIC
    )
    metadata: dict[str, Any] = {"source": source.name, "image": True}
    if source.chat_id is not None:
        metadata["chat_id"] = source.chat_id
    points, _ = await cat.vector_memory_handler.get_all_tenant_points(
        collection,
        metadata=metadata,
        with_vectors=True,
    )
    return list(points or [])


_IMAGE_MAGIC: dict[str, tuple[bytes, ...]] = {
    "image/png": (b"\x89PNG",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/jpg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    "image/bmp": (b"BM",),
    "image/tiff": (b"II*\x00", b"MM\x00*"),
}


def _mime_matches_magic(data: bytes, mime_type: str | None) -> bool:
    """Whether ``data`` starts with the signature expected for ``mime_type``.

    Unknown or missing mime types are not checked (returns ``True``) to avoid
    false positives on formats without a known signature.
    """
    if not mime_type:
        return True
    mime = mime_type.split(";", 1)[0].strip().lower()
    if mime == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    signatures = _IMAGE_MAGIC.get(mime)
    if signatures is None:
        return True
    return any(data.startswith(signature) for signature in signatures)


def _validate_image_bytes(data: bytes, mime_type: str | None) -> str | None:
    """Return a reason when image bytes are undecodable, else ``None``."""
    if not data:
        return "zero bytes"
    if not _mime_matches_magic(data, mime_type):
        return f"magic bytes do not match {mime_type}"
    return None


def _decode_base64_image(value: Any) -> bytes | None:
    """Decode an ``image_base64`` entry, returning ``None`` when invalid or empty."""
    if not isinstance(value, str) or not value:
        return None
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError, TypeError):
        return None
    return data or None


async def _file_exists(cat, filename: str, folder: str) -> bool | None:
    """Check a file in the owner folder when the file manager supports it.

    Returns ``None`` when the file manager does not expose ``file_exists`` so
    the identity check degrades to the checks that do not need it.
    """
    file_exists = getattr(cat.file_manager, "file_exists", None)
    if not callable(file_exists):
        return None
    return bool(await asyncio.to_thread(file_exists, filename, folder))


def _vector_length(vector: Any) -> int | None:
    """Length of a point vector, handling named-vector dicts."""
    if isinstance(vector, dict):
        lengths = [
            len(value) for value in vector.values()
            if isinstance(value, (list, tuple))
        ]
        return lengths[0] if lengths else None
    if isinstance(vector, (list, tuple)):
        return len(vector)
    return None


async def _diagnose_image_bytes(
    cat,
    source: IngestionSource,
    images: list[dict],
    folder: str,
) -> tuple[int, dict[int, bytes]]:
    """Validate the stored image bytes and return ``(undecodable_count, bytes_by_index)``.

    Checks both the ``.rabbithole/<sha>.imgN`` files and any ``image_base64``
    entry present in the ``.json`` images list: invalid base64, zero bytes and
    magic bytes contradicting ``image_mime_type`` are undecodable.
    """
    invalid_indices: set[int] = set()
    bytes_by_index: dict[int, bytes] = {}
    for index, entry in enumerate(images):
        entry = entry if isinstance(entry, dict) else {}
        mime_type = entry.get("image_mime_type")
        img_path = os.path.join(FOLDER, f"{source_id(source.name)}.img{index}")
        raw = await asyncio.to_thread(cat.file_manager.read_file, img_path, folder)
        if raw is not None:
            bytes_by_index[index] = raw
            if _validate_image_bytes(raw, mime_type) is not None:
                invalid_indices.add(index)
        if "image_base64" in entry:
            data = _decode_base64_image(entry.get("image_base64"))
            if data is None:
                invalid_indices.add(index)
            else:
                if index not in bytes_by_index:
                    bytes_by_index[index] = data
                if _validate_image_bytes(data, mime_type) is not None:
                    invalid_indices.add(index)
    return len(invalid_indices), bytes_by_index


async def _diagnose_image_orphans(
    cat,
    source: IngestionSource,
    images: list[dict],
    points: list[Any],
    image_bytes_by_index: dict[int, bytes],
    folder: str,
) -> int:
    """Count identity mismatches between stored images and image points.

    A count deficit is owned by ``multimodal.image_points_missing``, so this
    check only runs when the point count is not below the image count. It
    verifies that every image point has a non-empty ``metadata.image_file``
    that exists in the file manager, that every ``.imgN`` file exists, that
    each image's deterministic saved file name (derived from its bytes and mime
    type; the source name for an image source) is referenced by a point, and
    that there are no extra image points beyond the image entries. Existence
    checks are skipped when the file manager does not expose ``file_exists``.
    """
    if len(points) < len(images):
        return 0
    orphan = 0
    point_files: list[str] = []
    for point in points:
        metadata = (point.payload or {}).get("metadata") or {}
        image_file = metadata.get("image_file")
        if not isinstance(image_file, str) or not image_file:
            orphan += 1
            continue
        point_files.append(image_file)
        if await _file_exists(cat, image_file, folder) is False:
            orphan += 1
    point_file_set = set(point_files)
    if len(points) > len(images):
        orphan += len(points) - len(images)
    is_image_source = (mimetypes.guess_type(source.name)[0] or "").startswith("image/")
    for index, entry in enumerate(images):
        entry = entry if isinstance(entry, dict) else {}
        img_path = os.path.join(FOLDER, f"{source_id(source.name)}.img{index}")
        if await _file_exists(cat, img_path, folder) is False:
            orphan += 1
        data = image_bytes_by_index.get(index)
        if data is None:
            continue
        if is_image_source:
            expected = source.name
        else:
            mime_type = entry.get("image_mime_type") or "image/jpeg"
            expected = image_file_name(source.name, index, mime_type, data)
        if expected not in point_file_set:
            orphan += 1
    return orphan


@hook(priority=0)
async def rabbithole_diagnoses_ingestion(
    findings: list[Finding],
    source: IngestionSource,
    phase_id: str,
    cat,
) -> list[Finding]:
    """Report multimodal image artifacts missing or inconsistent for a source.

    Fired by the core phases during a doctor run. No-op when the active embedder
    is not multimodal or the phase is not one of the image-producing phases.
    Read-only: reads the stored ``.rabbithole/<sha>.json`` payload, the
    ``.imgN`` image bytes and the source's image points, never writes, embeds
    or deletes anything.
    """
    if not await is_multimodal_embedder_active(cat):
        return findings
    if phase_id not in ("parsing_chunking", "embedding"):
        return findings

    images = await _read_image_entries(cat, source)
    if phase_id == "parsing_chunking" and not images:
        return findings
    points = await _image_points(cat, source)
    extra: list[Finding] = []
    folder = owner_folder(source.agent_id, source.chat_id)
    image_entries = images or []

    if image_entries and len(points) < len(image_entries):
        extra.append(Finding(
            code="multimodal.image_points_missing",
            severity="warning",
            detail=(
                f"The source {source.name} has {len(image_entries)} image(s) but "
                f"{len(points)} image point(s)"
            ),
            count=len(points),
            expected=len(image_entries),
        ))

    undecodable, image_bytes_by_index = await _diagnose_image_bytes(
        cat, source, image_entries, folder
    )
    if undecodable:
        extra.append(Finding(
            code="multimodal.image_undecodable",
            severity="error",
            detail=(
                f"{undecodable} stored image artifact(s) for the source "
                f"{source.name} are undecodable or have a mime mismatch"
            ),
            count=undecodable,
        ))

    orphans = await _diagnose_image_orphans(
        cat, source, image_entries, points, image_bytes_by_index, folder
    )
    if orphans:
        extra.append(Finding(
            code="multimodal.image_orphans",
            severity="warning",
            detail=(
                f"{orphans} image artifact(s) for the source {source.name} "
                "do not match the stored image points"
            ),
            count=orphans,
        ))

    if phase_id == "embedding":
        deferred = sum(1 for point in points if not point.vector)
        if deferred:
            extra.append(Finding(
                code="multimodal.image_vector_deferred",
                severity="warning",
                detail=(
                    f"{deferred} image point(s) for the source {source.name} "
                    "have an empty vector"
                ),
                count=deferred,
            ))
            extra.append(Finding(
                code="multimodal.image_embed_failed",
                severity="error",
                detail=(
                    f"{deferred} image point(s) for the source {source.name} "
                    "have a None or empty vector"
                ),
                count=deferred,
            ))
        leaked = sum(
            1 for point in points
            if _has_image_payload((point.payload or {}).get("metadata") or {})
        )
        if leaked:
            extra.append(Finding(
                code="multimodal.image_payload_leak",
                severity="error",
                detail=(
                    f"{leaked} image point(s) for the source {source.name} "
                    "carry image_base64 in their metadata"
                ),
                count=leaked,
            ))
        non_empty_vectors = [point.vector for point in points if point.vector]
        if non_empty_vectors:
            size = await embedding_size(await cat.lizard.embedder())
            mismatched = sum(
                1 for vector in non_empty_vectors
                if _vector_length(vector) not in (None, size)
            )
            if mismatched:
                extra.append(Finding(
                    code="multimodal.image_dim_mismatch",
                    severity="error",
                    detail=(
                        f"{mismatched} image point(s) for the source {source.name} "
                        f"have a vector length different from the embedder size {size}"
                    ),
                    count=mismatched,
                    expected=size,
                ))

    return [*findings, *extra]
