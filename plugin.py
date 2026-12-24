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

import os

from cat import hook
from cat.log import log
from cat.looking_glass.models import AgenticWorkflowTask
from cat.services.memory.models import PointStruct, VectorMemoryType

from .ingestion import (
    build_image_points,
    collect_document_images,
    delete_source_image_files,
    delete_source_storage_images,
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
