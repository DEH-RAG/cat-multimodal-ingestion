"""Multimodal ingestion helpers (image extraction and image-point building).

These functions own the image-handling behaviour that MyCAT historically kept
in the core ``RabbitHole``: collecting the images produced by multimodal
parsers before chunking, and building the ``PointStruct`` image points
(embed via ``embed_images``, save as files via ``save_file``, metadata with
``image=True`` / ``image_file``). The core now only fires the two no-op hooks
(``rabbithole_collects_document_images`` / ``rabbithole_stores_image_points``);
this module implements them.

Importing this module has zero side effects.
"""

import asyncio
import base64
import hashlib
import mimetypes
import os
import re
import time
import uuid
from typing import Literal

from langchain_core.documents import Document

from cat.services.factory.embedder import is_multimodal_embedder
from cat.services.memory.models import PointStruct


async def is_multimodal_embedder_active(cat) -> bool:
    """Check whether the active embedder supports multimodality.

    Mirrors the detection the core RabbitHole used to run: the active embedder
    instance is resolved to its settings class and ``is_multimodal()`` tells
    whether the images extracted by multimodal parsers should be embedded and
    stored in memory.

    The embedder factory must be resolved with the LIZARD's plugin manager
    (system context): the ``factory_allowed_embedders`` hooks are declared with
    a ``lizard`` parameter and ``MadHatter.context_execute_hook`` passes the
    caller under the keyword ``lizard`` only when the executing manager belongs
    to BillTheLizard. ``cat`` here is the CheshireCat (or a StrayCat exposing
    ``.lizard`` via BotMixin).
    """
    lizard = getattr(cat, "lizard", None)
    if lizard is None:
        return False

    embedder = await lizard.embedder()

    from cat.services.service_factory import ServiceFactory

    sp = ServiceFactory(
        agent_key=lizard.agent_key,
        hook_manager=lizard.plugin_manager,
        factory_allowed_handler_name="factory_allowed_embedders",
        setting_category="embedder",
        schema_name="languageEmbedderName",
    )
    embedder_config = await sp.get_config_class_from_adapter(embedder)
    if embedder_config is not None:
        return bool(embedder_config.is_multimodal())

    # Custom/instance embedders not registered in the factory (e.g. test
    # fakes, ad-hoc instances): fall back to an instance-level check so the
    # multimodal path still works for them.
    return is_multimodal_embedder(embedder)


def collect_document_images(docs: list[Document]) -> list[dict]:
    """Collect the images extracted by multimodal parsers from the parsed documents.

    Multimodal parsers (e.g. the PLUS ``UnstructuredParser`` configured with
    ``extract_image_block_to_payload=True``) attach each extracted image to the
    parsed ``Document`` metadata as a base64-encoded payload in ``image_base64``,
    with the mime type in ``image_mime_type``. Walks the parsed documents and
    returns one entry per image, carrying the raw bytes ready to be embedded and
    the base64 payload metadata.

    Returns:
        A list of dicts with keys ``image_base64``, ``image_bytes`` and
        ``image_mime_type`` (defaulting to ``image/jpeg``).
    """
    images: list[dict] = []
    for doc in docs:
        image_base64 = doc.metadata.get("image_base64")
        if not image_base64:
            continue
        images.append({
            "image_base64": image_base64,
            "image_bytes": base64.b64decode(image_base64),
            "image_mime_type": doc.metadata.get("image_mime_type", "image/jpeg"),
        })
    return images


def _strip_image_payload(value) -> None:
    """Remove every ``image_base64`` key from a nested dict/list structure."""
    if isinstance(value, dict):
        value.pop("image_base64", None)
        for item in value.values():
            _strip_image_payload(item)
    elif isinstance(value, list):
        for item in value:
            _strip_image_payload(item)


def strip_image_payload(docs: list[Document]) -> None:
    """Drop the transient parser ``image_base64`` payload from the documents.

    Called by the plugin after the images have been collected: the payload must
    never reach the text chunk metadata or the vector DB (it would bloat the
    payloads and be forwarded to the LLM on recall).

    The payload is stripped recursively because chunkers copy the whole parser
    metadata into ``metadata["source_chunks"][*]["metadata"]``, where each chunk
    ends up carrying a full copy of every page's base64 image payload.
    """
    for doc in docs:
        _strip_image_payload(doc.metadata)


def image_stem(source: str) -> str:
    """The sanitized stem of a source name used for its derived image files."""
    stem = os.path.splitext(os.path.basename(source))[0]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", stem).strip("._") or "image"


def image_file_name(source: str, index: int, mime_type: str, image_bytes: bytes) -> str:
    """Deterministic, unique file name for an extracted image.

    The stem comes from the source file name so the association between an
    image and the document it was extracted from is recoverable by name.
    """
    ext = mimetypes.guess_extension(mime_type or "") or ".png"
    digest = hashlib.sha256(image_bytes).hexdigest()[:8]
    return f"{image_stem(source)}_img_{index}_{digest}{ext}"


def derived_image_file_pattern(source: str) -> re.Pattern:
    """The regex of the derived image file names of ``source`` (``<stem>_img_<index>_<digest>.<ext>``)."""
    return re.compile(rf"^{re.escape(image_stem(source))}_img_\d+_[0-9a-f]{{8}}\.[A-Za-z0-9]+$")


def _entry_image_bytes(cat, source: str, chat_id: str | None, index: int, entry) -> bytes:
    """The bytes of one image entry: ``image_bytes``/``image_base64`` when present, else one read from ``.rabbithole``."""
    if isinstance(entry, dict):
        data = entry.get("image_bytes")
        if data is not None:
            return data
        encoded = entry.get("image_base64")
        if encoded:
            return base64.b64decode(encoded)
    from cat.rabbit_hole.chunks import read_image_bytes

    data = read_image_bytes(cat.file_manager, cat.agent_key, chat_id, source, index)
    if data is None:
        raise FileNotFoundError(f"The image {index} of {source} is missing")
    return data


async def delete_source_storage_images(cat, path: str, source_name: str) -> None:
    """Remove orphaned derived image files of ``source_name`` from the owner storage folder.

    Scans the folder for files matching the source's derived image naming pattern
    (``<stem>_img_<index>_<digest>.<ext>``) and removes only those: the source file,
    unrelated sources and the ``.rabbithole`` artifacts are never touched.
    """
    list_files = getattr(cat.file_manager, "list_files", None)
    if not callable(list_files):
        return
    pattern = derived_image_file_pattern(source_name)
    files = await asyncio.to_thread(list_files, path)
    for entry in files or []:
        name = getattr(entry, "name", None)
        if not isinstance(name, str):
            continue
        basename = os.path.basename(name)
        if pattern.match(basename):
            cat.file_manager.remove_file(os.path.join(path, basename))


async def delete_source_image_files(cat, collection_id: str, path: str, source_name: str) -> None:
    """Remove every stored image file extracted from ``source_name``.

    Image points carry ``metadata.image == True`` and the saved file name in
    ``metadata.image_file``; query them by source before the points are deleted
    and remove the corresponding files from the agent storage. Works with any
    BaseVectorDatabaseHandler implementation (Qdrant or the Neo4j GraphRAG one).
    """
    offset = None
    while True:
        points, offset = await cat.vector_memory_handler.get_all_tenant_points(
            collection_name=collection_id, limit=100, offset=offset,
            metadata={"source": source_name, "image": True},
        )
        for point in points:
            image_file = (point.payload or {}).get("metadata", {}).get("image_file")
            if image_file:
                cat.file_manager.remove_file(os.path.join(path, image_file))
        if offset is None:
            break


async def _run_in_ingestion_executor(cat, func, *args):
    """Run a heavy ingestion callable on the core's dedicated ingestion lane.

    The phase-based core exposes ``cat.rabbit_hole.run_in_ingestion_executor`` as
    a plain function; the old ``run_in_ingestion_executor`` hook was removed.
    Fall back to the default executor when the function is unavailable (older
    cores).
    """
    try:
        from cat.rabbit_hole import run_in_ingestion_executor as _execute
    except ImportError:
        _execute = None
    if _execute is not None:
        return await _execute(func, *args)
    task = func if not args else (lambda: func(*args))
    return await asyncio.to_thread(task)


async def build_image_points(
    cat,
    images: list[dict],
    source: str,
    source_bytes: bytes | None,
    metadata: dict | None,
    file_hash: str | None,
    chat_id: str | None,
    *,
    vectors: Literal["embed", "empty"] = "embed",
    on_embed_failure: Literal["drop", "keep_empty"] = "drop",
) -> list[PointStruct]:
    """Embed the collected images and build their ``PointStruct`` list.

    Called by the core ``RabbitHole.store_documents`` through the
    ``rabbithole_stores_image_points`` hook; the core appends the returned
    points to the same collection as the text chunks. Images are processed one
    at a time: an entry may carry ``image_bytes``/``image_base64`` (non-PDF
    path) or be a reference entry whose bytes are read from ``.rabbithole`` via
    ``chunks.read_image_bytes`` (streaming PDF path). Each image is embedded in
    its own one-image ``embed_images([bytes])`` call, saved as its derived
    ``image_file`` and released before the next one.

    Args:
        cat: The CheshireCat (agent-scoped) that owns the embedder and storage.
        images: Collected image entries (bytes present, or reference entries
            with metadata only).
        source: The source name (file name or URL).
        source_bytes: Raw bytes of the ingested source file, used when the
            source itself is an image.
        metadata: Optional extra metadata carried on every image point.
        file_hash: Hash of the source, stored on the point metadata.
        chat_id: Conversation id when the ingestion is chat-scoped.
        vectors: ``"embed"`` (default) embeds the images with the active
            embedder; ``"empty"`` skips embedding entirely and builds the
            points with ``vector={}`` (the efficient-ingestion
            ``parsing_chunking`` phase defers embedding to a later phase).
        on_embed_failure: In ``"embed"`` mode, how a failed/skipped image embed
            (``None`` vector placeholder) is handled: ``"drop"`` (default)
            drops the image entirely (file not saved, no point); ``"keep_empty"``
            saves the file and keeps a payload-only point (``vector={}``) so a
            later ``embedding`` phase can retry it. No-op in ``"empty"`` mode.

    Returns:
        One ``PointStruct`` per image: embedded vectors in ``"embed"`` mode
        (failed/skipped embeds, ``None`` placeholders, are dropped entirely
        unless ``on_embed_failure="keep_empty"`` keeps them payload-only),
        ``vector={}`` in ``"empty"`` mode.
    """
    is_image_source = (mimetypes.guess_type(source)[0] or "").startswith("image/")

    if is_image_source:
        if source_bytes is not None:
            whole_image = source_bytes
        elif images:
            whole_image = _entry_image_bytes(cat, source, chat_id, 0, images[0])
        else:
            whole_image = None
        if vectors == "empty":
            files_and_vectors = [(source, {})] if whole_image is not None else []
        elif whole_image is None:
            files_and_vectors = []
        else:
            embedder = await cat.lizard.embedder()
            embeds = await _run_in_ingestion_executor(cat, lambda: embedder.embed_images([whole_image]))
            if embeds and embeds[0] is not None:
                files_and_vectors = [(source, embeds[0])]
            elif on_embed_failure == "keep_empty":
                files_and_vectors = [(source, {})]
            else:
                files_and_vectors = []
        whole_image = None
    elif vectors == "empty":
        files_and_vectors = []
        for idx, img in enumerate(images):
            data = _entry_image_bytes(cat, source, chat_id, idx, img)
            mime_type = img.get("image_mime_type") or "image/jpeg"
            img_file = image_file_name(source, idx, mime_type, data)
            await cat.save_file(data, mime_type, img_file, chat_id)
            files_and_vectors.append((img_file, {}))
            data = None
    else:
        embedder = await cat.lizard.embedder()
        files_and_vectors = []
        for idx, img in enumerate(images):
            data = _entry_image_bytes(cat, source, chat_id, idx, img)
            mime_type = img.get("image_mime_type") or "image/jpeg"
            embeds = await _run_in_ingestion_executor(
                cat, lambda bytes_=data: embedder.embed_images([bytes_])
            )
            vector = embeds[0] if embeds else None
            if vector is None:
                if on_embed_failure == "keep_empty":
                    img_file = image_file_name(source, idx, mime_type, data)
                    await cat.save_file(data, mime_type, img_file, chat_id)
                    files_and_vectors.append((img_file, {}))
                data = None
                continue
            img_file = image_file_name(source, idx, mime_type, data)
            await cat.save_file(data, mime_type, img_file, chat_id)
            files_and_vectors.append((img_file, vector))
            data = None

    return [
        PointStruct(
            id=uuid.uuid4().hex,
            vector=vector,
            payload={
                "page_content": f"[Image] {source}",
                "metadata": {
                    **(metadata or {}),
                    "source": source,
                    "when": time.time(),
                    "hash": file_hash,
                    "image": True,
                    "image_file": image_file,
                    **({"chat_id": chat_id} if chat_id else {}),
                },
            },
        )
        for image_file, vector in files_and_vectors
    ]
