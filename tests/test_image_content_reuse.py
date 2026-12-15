"""Standalone regression suite for image content reuse across identical sources.

Proves that the core content-dedup copy path covers the multimodal image
artifacts:

- ``ParsingChunkingPhase.copy`` copies the donor's ``.imgN`` files and image
  entries for the duplicate source without re-running the parser or the
  ``rabbithole_collects_document_images`` extraction hook;
- ``EmbeddingPhase.copy`` copies every point of the donor source, including
  the image points (``image=True``), without re-running ``embed_images`` or
  rebuilding image points, and saves the copy's own derived image file;
- a stale donor image artifact (missing ``.imgN``) or a stale donor image
  point (hash mismatch) falls through to ``process`` instead of copying.

Import-safe per plugin rules: the ENTIRE body lives inside
``if __name__ == "__main__":`` and importing this file executes zero code.
Uses the dedicated Redis test DB (``CAT_REDIS_DB=1``) only for the core donor
index, with scoped cleanup of the keys created by this run; no production data
is touched.

Run from the host venv with the core checkout on ``PYTHONPATH``:

    python tests/test_image_content_reuse.py
"""

if __name__ == "__main__":
    import asyncio
    import base64
    import importlib.util
    import json
    import os
    import shutil
    import sys
    import tempfile
    import traceback
    import uuid
    from types import SimpleNamespace

    # Test-only environment defaults so the script is self-contained; the
    # Redis DB is the dedicated test DB (never production db=0).
    os.environ.setdefault("CAT_API_KEY", "test_api_key")
    os.environ.setdefault("CAT_ADMIN_DEFAULT_PASSWORD", "test_admin_password")
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789_abcdefghij")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789_abcdefghij")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")
    os.environ.setdefault("CAT_REDIS_HOST", "127.0.0.1")
    os.environ.setdefault("CAT_REDIS_PORT", "6379")
    os.environ.setdefault("CAT_REDIS_DB", "1")

    from langchain_core.documents import Document

    from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
    from cat.core_plugins.base_plugin.parsers import MimeTypeBasedParser
    from cat.db.cruds import ingestions as crud_ingestions
    from cat.db.database import get_async_db
    from cat.rabbit_hole import RabbitHole, chunks, engine
    from cat.rabbit_hole import phases as phases_module
    from cat.rabbit_hole.phases import (
        EmbeddingPhase,
        IngestionSource,
        ParsingChunkingPhase,
    )
    from cat.services.factory.embedder import MultimodalEmbeddings
    from cat.services.memory.models import VectorMemoryType

    # Load the plugin package from this worktree (the host normally installs it
    # under ``cat.plugins.cat_multimodal_ingestion``).
    _PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _spec = importlib.util.spec_from_file_location(
        "cat.plugins.cat_multimodal_ingestion",
        os.path.join(_PLUGIN_DIR, "plugin.py"),
        submodule_search_locations=[_PLUGIN_DIR],
    )
    plugin = importlib.util.module_from_spec(_spec)
    sys.modules["cat.plugins.cat_multimodal_ingestion"] = plugin
    _spec.loader.exec_module(plugin)
    from cat.plugins.cat_multimodal_ingestion.ingestion import image_file_name

    IMAGE_BYTES = b"\x89PNG\r\n\x1a\n" + b"content-reuse-image"
    IMAGE_B64 = base64.b64encode(IMAGE_BYTES).decode()
    COLLECTION = str(VectorMemoryType.DECLARATIVE)

    class FakeMultimodalEmbedder(MultimodalEmbeddings):
        """Multimodal embedder that records every image-embedding call."""

        def __init__(self):
            self.embed_images_calls = []

        def embed_documents(self, texts):
            return [[0.1] * 4 for _ in texts]

        def embed_query(self, text):
            return [0.1] * 4

        def embed_image(self, image):
            return [0.2] * 4

        def embed_images(self, images):
            self.embed_images_calls.append(list(images))
            return [[0.2] * 4 for _ in images]

    class FakePluginManager:
        """Dispatch the two multimodal hooks to the plugin, pass through the rest."""

        def __init__(self, cat):
            self.cat = cat
            self.hook_calls = []

        async def execute_hook(self, name, *args, caller=None):
            self.hook_calls.append(name)
            if name == "rabbithole_collects_document_images":
                return await plugin.rabbithole_collects_document_images.function(*args, self.cat)
            if name == "rabbithole_stores_image_points":
                return await plugin.rabbithole_stores_image_points.function(*args, self.cat)
            return args[0] if args else None

    class FakeLizard:
        """Minimal lizard exposing the active embedder and plugin manager."""

        def __init__(self, embedder, plugin_manager):
            self._embedder = embedder
            self.agent_key = "agent"
            self.plugin_manager = plugin_manager

        async def embedder(self):
            return self._embedder

    class FakeVectorHandler:
        """In-memory vector store with metadata filtering and point replacement."""

        def __init__(self):
            self.collections = {}

        async def get_all_tenant_points(
            self, collection_name, metadata=None, with_vectors=True, **kwargs
        ):
            points = self.collections.get(collection_name, [])
            if metadata:
                points = [
                    point for point in points
                    if all(
                        ((point.payload or {}).get("metadata") or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(points), None

        async def add_points_to_tenant(self, collection_name, points):
            self.collections.setdefault(collection_name, []).extend(points)

        async def delete_tenant_points_by_ids(self, collection_name, ids):
            ids = set(ids)
            self.collections[collection_name] = [
                point for point in self.collections.get(collection_name, [])
                if point.id not in ids
            ]

    class FakeChunker:
        """Pass-through chunker: the parsed documents are already the chunks."""

        splitter = SimpleNamespace(chunk_size=1000, chunk_overlap=100)

        async def split_documents(self, docs):
            return docs

    class FakeCat:
        """Agent-scoped cat with the file manager, vector store and hooks the phases use."""

        def __init__(self, agent_key, file_manager, embedder):
            self.agent_key = agent_key
            self.file_manager = file_manager
            self.vector_memory_handler = FakeVectorHandler()
            self.chunker = FakeChunker()
            self.plugin_manager = FakePluginManager(self)
            self.lizard = FakeLizard(embedder, self.plugin_manager)
            self.save_file_calls = []

        async def file_handlers(self):
            return {}

        async def save_file(self, file_bytes, content_type, source, chat_id=None):
            self.save_file_calls.append((source, chat_id))
            folder = self.agent_key if chat_id is None else os.path.join(self.agent_key, chat_id)
            self.file_manager.write_file(file_bytes, source, folder)

    class Harness:
        """One isolated agent with a temp file manager and a fresh embedder."""

        def __init__(self):
            self.agent = f"agent-{uuid.uuid4().hex}"
            self.tmp = tempfile.mkdtemp(prefix="cat-multimodal-reuse-")
            self.file_manager = LocalFileManager()
            self.file_manager._root_dir = self.tmp
            self.embedder = FakeMultimodalEmbedder()
            self.cat = FakeCat(self.agent, self.file_manager, self.embedder)
            self.rabbit_hole = RabbitHole()
            self.rabbit_hole.cat = self.cat
            self.rabbit_hole.stray = None
            self.parsing = ParsingChunkingPhase(self.rabbit_hole)
            self.embedding = EmbeddingPhase(self.rabbit_hole)
            self.by_id = {self.parsing.id: self.parsing, self.embedding.id: self.embedding}
            self.parse_calls = []
            self.extraction_calls = []
            self.image_point_builds = []

        def write_source(self, name, data):
            folder = chunks.owner_folder(self.agent, None)
            self.file_manager.write_file(data, name, folder)

        async def run_parsing(self, name, data):
            self.write_source(name, data)
            source = IngestionSource(self.agent, None, name)
            return await engine.run_phase(
                self.parsing, source, self.cat, {}, self.by_id,
            )

        async def run_embedding(self, name):
            source = IngestionSource(self.agent, None, name)
            return await engine.run_phase(
                self.embedding, source, self.cat, {}, self.by_id,
            )

        async def points_of(self, name):
            points, _ = await self.cat.vector_memory_handler.get_all_tenant_points(
                COLLECTION, metadata={"source": name}, with_vectors=True,
            )
            return points

        async def cleanup(self):
            try:
                db = get_async_db()
                keys = [key async for key in db.scan_iter(f"{engine.REUSE_DONOR_PREFIX}*")]
                for key in keys:
                    raw = await db.get(key)
                    if not raw:
                        continue
                    try:
                        donor = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if donor.get("agent") == self.agent:
                        await db.delete(key)
            finally:
                shutil.rmtree(self.tmp, ignore_errors=True)

    async def _with_patches(harness, body):
        """Run ``body`` with the core parser/settings/status patched for the harness."""
        original_parse = MimeTypeBasedParser.parse
        original_settings = phases_module.service_settings
        original_get_status = crud_ingestions.get_status
        original_collect = plugin.collect_document_images
        original_build = plugin.build_image_points

        def fake_parse(self, blob):
            harness.parse_calls.append(blob)
            return [Document(
                page_content="long text content " * 20,
                metadata={"image_base64": IMAGE_B64, "image_mime_type": "image/png"},
            )]

        async def fake_settings(key_id, category):
            return {"name": "test", "value": {}}

        async def fake_get_status(agent_id, chat_id, source):
            return {"metadata": {}}

        def counting_collect(docs):
            harness.extraction_calls.append(len(docs))
            return original_collect(docs)

        async def counting_build(*args, **kwargs):
            harness.image_point_builds.append(args[2] if len(args) > 2 else kwargs.get("source"))
            return await original_build(*args, **kwargs)

        MimeTypeBasedParser.parse = fake_parse
        phases_module.service_settings = fake_settings
        crud_ingestions.get_status = fake_get_status
        plugin.collect_document_images = counting_collect
        plugin.build_image_points = counting_build
        try:
            return await body()
        finally:
            MimeTypeBasedParser.parse = original_parse
            phases_module.service_settings = original_settings
            crud_ingestions.get_status = original_get_status
            plugin.collect_document_images = original_collect
            plugin.build_image_points = original_build

    async def test_identical_image_sources_copy_img_files_and_image_points():
        harness = Harness()
        content = b"identical image content " + uuid.uuid4().bytes
        donor_name, copy_name = "donor.pdf", "copy.pdf"
        try:
            async def body():
                # Donor: parse + extract + embed once.
                assert (await harness.run_parsing(donor_name, content)).status == "done"
                assert (await harness.run_embedding(donor_name)).status == "done"
                assert len(harness.parse_calls) == 1, harness.parse_calls
                assert len(harness.extraction_calls) == 1, harness.extraction_calls
                assert len(harness.embedder.embed_images_calls) == 1, harness.embedder.embed_images_calls
                assert len(harness.image_point_builds) == 1, harness.image_point_builds
                assert len(harness.cat.save_file_calls) == 1, harness.cat.save_file_calls

                donor_points = await harness.points_of(donor_name)
                donor_image_points = [
                    point for point in donor_points
                    if point.payload["metadata"].get("image")
                ]
                assert len(donor_image_points) == 1, donor_points
                donor_image = donor_image_points[0]

                # Duplicate: parsing copy writes the .imgN files, no parse/extraction.
                assert (await harness.run_parsing(copy_name, content)).status == "done"
                assert len(harness.parse_calls) == 1, "the duplicate must not re-parse"
                assert len(harness.extraction_calls) == 1, "the duplicate must not re-extract images"
                folder = chunks.owner_folder(harness.agent, None)
                donor_img = os.path.join(chunks.FOLDER, f"{chunks.source_id(donor_name)}.img0")
                copy_img = os.path.join(chunks.FOLDER, f"{chunks.source_id(copy_name)}.img0")
                assert harness.file_manager.read_file(donor_img, folder) == IMAGE_BYTES
                assert harness.file_manager.read_file(copy_img, folder) == IMAGE_BYTES, (
                    "ParsingChunkingPhase.copy must copy the donor's .imgN files"
                )
                copy_payload = json.loads(
                    harness.file_manager.read_file(
                        os.path.join(chunks.FOLDER, f"{chunks.source_id(copy_name)}.json"), folder,
                    )
                )
                assert len(copy_payload["images"]) == 1, copy_payload

                # Duplicate: embedding copy copies all points, including the image point.
                assert (await harness.run_embedding(copy_name)).status == "done"
                assert len(harness.embedder.embed_images_calls) == 1, (
                    "the duplicate must not re-embed images"
                )
                assert len(harness.image_point_builds) == 1, (
                    "the duplicate must not rebuild image points"
                )
                copy_image_file = image_file_name(copy_name, 0, "image/png", IMAGE_BYTES)
                assert harness.cat.save_file_calls == [
                    (donor_image.payload["metadata"]["image_file"], None),
                    (copy_image_file, None),
                ], "the duplicate saves its own derived image file"

                copy_points = await harness.points_of(copy_name)
                copy_image_points = [
                    point for point in copy_points
                    if point.payload["metadata"].get("image")
                ]
                assert len(copy_image_points) == 1, copy_points
                copy_image = copy_image_points[0]
                assert copy_image.payload["metadata"]["source"] == copy_name
                assert copy_image.payload["metadata"]["image"] is True
                assert copy_image.payload["metadata"]["image_file"] == copy_image_file
                assert copy_image.payload["metadata"]["image_file"] != donor_image.payload["metadata"]["image_file"]
                assert copy_image.payload["page_content"] == f"[Image] {copy_name}"
                assert copy_image.payload["metadata"]["hash"] == donor_image.payload["metadata"]["hash"]
                assert copy_image.vector == donor_image.vector
                assert harness.file_manager.read_file(copy_image_file, folder) == IMAGE_BYTES
                assert harness.file_manager.read_file(
                    donor_image.payload["metadata"]["image_file"], folder
                ) == IMAGE_BYTES, "the donor's image file stays"
                assert len(copy_points) == len(donor_points), (copy_points, donor_points)
                assert {point.id for point in copy_points}.isdisjoint(
                    {point.id for point in donor_points}
                ), "the copied points must get fresh ids"
                return {
                    "parse_calls": len(harness.parse_calls),
                    "extraction_calls": len(harness.extraction_calls),
                    "embed_images_calls": len(harness.embedder.embed_images_calls),
                    "image_point_builds": len(harness.image_point_builds),
                    "save_file_calls": len(harness.cat.save_file_calls),
                    "donor_points": len(donor_points),
                    "copy_points": len(copy_points),
                    "copy_image_points": len(copy_image_points),
                    "copy_img_bytes": len(harness.file_manager.read_file(copy_img, folder)),
                    "copy_image_file": copy_image_file,
                }

            return await _with_patches(harness, body)
        finally:
            await harness.cleanup()

    async def test_stale_donor_image_falls_through_to_process():
        harness = Harness()
        content = b"stale image content " + uuid.uuid4().bytes
        donor_name, copy_name = "stale_donor.pdf", "stale_copy.pdf"
        try:
            async def body():
                assert (await harness.run_parsing(donor_name, content)).status == "done"
                assert (await harness.run_embedding(donor_name)).status == "done"
                assert len(harness.parse_calls) == 1, harness.parse_calls

                # Corrupt the donor's image artifact: the .imgN file is gone.
                folder = chunks.owner_folder(harness.agent, None)
                donor_img = os.path.join(chunks.FOLDER, f"{chunks.source_id(donor_name)}.img0")
                assert harness.file_manager.remove_file(os.path.join(folder, donor_img))

                # The duplicate must not copy the stale donor: it falls through to process.
                assert (await harness.run_parsing(copy_name, content)).status == "done"
                assert len(harness.parse_calls) == 2, (
                    "a stale donor image must fall through to process"
                )
                copy_img = os.path.join(chunks.FOLDER, f"{chunks.source_id(copy_name)}.img0")
                assert harness.file_manager.read_file(copy_img, folder) == IMAGE_BYTES
                return {
                    "parse_calls": len(harness.parse_calls),
                    "extraction_calls": len(harness.extraction_calls),
                    "copy_img_bytes": len(harness.file_manager.read_file(copy_img, folder)),
                }

            return await _with_patches(harness, body)
        finally:
            await harness.cleanup()

    async def test_stale_donor_image_point_falls_through_to_process():
        harness = Harness()
        content = b"stale point content " + uuid.uuid4().bytes
        donor_name, copy_name = "point_donor.pdf", "point_copy.pdf"
        try:
            async def body():
                assert (await harness.run_parsing(donor_name, content)).status == "done"
                assert (await harness.run_embedding(donor_name)).status == "done"
                assert len(harness.embedder.embed_images_calls) == 1, harness.embedder.embed_images_calls

                # Corrupt the donor's image point: its content hash no longer matches.
                donor_points = await harness.points_of(donor_name)
                donor_image = next(
                    point for point in donor_points
                    if point.payload["metadata"].get("image")
                )
                donor_image.payload["metadata"]["hash"] = "stale-hash"

                # Parsing still copies the chunks; embedding must reject the stale point set.
                assert (await harness.run_parsing(copy_name, content)).status == "done"
                assert len(harness.parse_calls) == 1, harness.parse_calls
                assert (await harness.run_embedding(copy_name)).status == "done"
                assert len(harness.embedder.embed_images_calls) == 2, (
                    "a stale donor image point must fall through to process"
                )
                copy_points = await harness.points_of(copy_name)
                copy_image = next(
                    point for point in copy_points
                    if point.payload["metadata"].get("image")
                )
                assert copy_image.payload["metadata"]["hash"] != "stale-hash"
                return {
                    "parse_calls": len(harness.parse_calls),
                    "embed_images_calls": len(harness.embedder.embed_images_calls),
                    "copy_points": len(copy_points),
                    "copy_image_hash": copy_image.payload["metadata"]["hash"],
                }

            return await _with_patches(harness, body)
        finally:
            await harness.cleanup()

    TESTS = [
        ("happy", test_identical_image_sources_copy_img_files_and_image_points),
        ("failure", test_stale_donor_image_falls_through_to_process),
        ("failure", test_stale_donor_image_point_falls_through_to_process),
    ]

    async def run_all(selected=None):
        """Run the selected tests (or all), printing PASS/FAIL and returning the failure count."""
        failed = 0
        ran = 0
        for case, test in TESTS:
            if selected and case != selected:
                continue
            ran += 1
            try:
                details = await test()
                print(f"PASS {test.__name__}: {details}")
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_image_content_reuse: {ran - failed}/{ran} passed")
        return failed

    selected_case = None
    if "--case" in sys.argv:
        selected_case = sys.argv[sys.argv.index("--case") + 1]
        if selected_case not in ("happy", "failure"):
            raise SystemExit(f"unknown case: {selected_case}")

    sys.exit(1 if asyncio.run(run_all(selected_case)) else 0)
