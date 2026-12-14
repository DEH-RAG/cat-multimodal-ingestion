"""Standalone regression suite for the multimodal ingestion diagnostic hook (todo 18).

Covers the read-only image diagnostics contributed by
``rabbithole_diagnoses_ingestion``:

- ``multimodal.image_points_missing`` (warning): the stored ``.rabbithole/<sha>.json``
  lists more images than the source's image points;
- ``multimodal.image_vector_deferred`` (warning): an image point carries an empty or
  ``None`` vector (embedding phase only);
- ``multimodal.image_payload_leak`` (error): an image point metadata carries
  ``image_base64`` at any depth (embedding phase only);
- a non-multimodal embedder is a no-op (incoming findings returned unchanged, no reads);
- the hook signature/registration (``findings, source, phase_id, cat``);
- read-only: no writes, no ``read_chunks``, no ``save_file``, no ``embed_images``.

Import-safe per plugin rules: the host imports every ``.py`` under the plugin
folder, so the ENTIRE body lives inside ``if __name__ == "__main__":`` and
importing this file executes zero code. No network, no Redis, no real vector
store: in-memory fakes only.

Run from the host venv with the core checkout on ``PYTHONPATH``:

    python tests/test_multimodal_diagnosis.py
"""

if __name__ == "__main__":
    import asyncio
    import importlib.util
    import inspect
    import json
    import os
    import sys
    import traceback
    from types import SimpleNamespace

    # Test-only environment defaults so the script is self-contained; nothing
    # here connects to Redis or any external service.
    os.environ.setdefault("CAT_API_KEY", "test_api_key")
    os.environ.setdefault("CAT_ADMIN_DEFAULT_PASSWORD", "test_admin_password")
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789_abcdefghij")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789_abcdefghij")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")
    os.environ.setdefault("CAT_REDIS_HOST", "127.0.0.1")
    os.environ.setdefault("CAT_REDIS_PORT", "6379")
    os.environ.setdefault("CAT_REDIS_DB", "1")

    from cat.looking_glass.mad_hatter.decorators.hook import CatHook  # noqa: E402
    from cat.rabbit_hole import chunks  # noqa: E402
    from cat.rabbit_hole.chunks import FOLDER, owner_folder, source_id  # noqa: E402
    from cat.rabbit_hole.diagnosis import Finding  # noqa: E402
    from cat.rabbit_hole.phases import IngestionSource  # noqa: E402
    from cat.services.factory.embedder import MultimodalEmbeddings  # noqa: E402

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
    ingestion = sys.modules["cat.plugins.cat_multimodal_ingestion.ingestion"]

    class FakeMultimodalEmbedder(MultimodalEmbeddings):
        """Multimodal embedder that fails if the diagnostic path tries to embed."""

        def __init__(self):
            self.embed_image_calls = []
            self.embed_images_calls = []

        def embed_documents(self, texts):
            return [[0.1] * 4 for _ in texts]

        def embed_query(self, text):
            return [0.1] * 4

        def embed_image(self, image):
            self.embed_image_calls.append(image)
            raise AssertionError("diagnose must never call embed_image")

        def embed_images(self, images):
            self.embed_images_calls.append(list(images))
            raise AssertionError("diagnose must never call embed_images")

    class FakeTextEmbedder:
        """Plain text-only embedder: no image API, not a MultimodalEmbeddings."""

        name = "FakeTextEmbedder"
        size = 4

        def embed_documents(self, texts):
            return [[0.1] * 4 for _ in texts]

        def embed_query(self, text):
            return [0.1] * 4

    class FakePluginManager:
        async def execute_hook(self, name, *args, caller=None):
            return args[0]

    class FakeLizard:
        def __init__(self, embedder, plugin_manager):
            self._embedder = embedder
            self.agent_key = "agent"
            self.plugin_manager = plugin_manager

        async def embedder(self):
            return self._embedder

    class FakeFileManager:
        """In-memory file manager: serves the stored payload and rejects writes."""

        def __init__(self, files):
            self.files = files
            self.read_calls = []
            self.writes = []

        def read_file(self, remote_filename, remote_root_dir=None):
            self.read_calls.append((remote_root_dir, remote_filename))
            return self.files.get((remote_root_dir, remote_filename))

        def write_file(self, *args, **kwargs):
            self.writes.append(("write_file", args, kwargs))
            raise AssertionError("diagnose must never write files")

        def remove_file(self, *args, **kwargs):
            self.writes.append(("remove_file", args, kwargs))
            raise AssertionError("diagnose must never remove files")

    class FakeVectorHandler:
        """In-memory vector store: returns the image points and rejects writes."""

        def __init__(self, points):
            self.points = list(points)
            self.calls = []
            self.writes = []

        async def get_all_tenant_points(
            self, collection_name, metadata=None, with_vectors=True, **kwargs
        ):
            self.calls.append((collection_name, metadata, with_vectors))
            return list(self.points), None

        async def add_points_to_tenant(self, *args, **kwargs):
            self.writes.append(("add", args, kwargs))
            raise AssertionError("diagnose must never write points")

        async def delete_tenant_points_by_ids(self, *args, **kwargs):
            self.writes.append(("delete", args, kwargs))
            raise AssertionError("diagnose must never delete points")

    class FakeCat:
        def __init__(self, files, points, embedder=None):
            self.plugin_manager = FakePluginManager()
            self.file_manager = FakeFileManager(files)
            self.lizard = FakeLizard(embedder or FakeMultimodalEmbedder(), self.plugin_manager)
            self.vector_memory_handler = FakeVectorHandler(points)
            self.read_chunks_calls = 0
            self.save_file_calls = 0

        def read_chunks(self, *args, **kwargs):
            self.read_chunks_calls += 1
            raise AssertionError("diagnose must never call read_chunks")

        async def save_file(self, *args, **kwargs):
            self.save_file_calls += 1
            raise AssertionError("diagnose must never call save_file")

    def _source(name="doc.pdf", chat_id=None):
        return IngestionSource("agent", chat_id, name)

    def _files_for(source, images):
        folder = owner_folder(source.agent_id, source.chat_id)
        sha = source_id(source.name)
        payload = {"docs": [], "images": images}
        return {
            (folder, os.path.join(FOLDER, f"{sha}.json")): json.dumps(payload).encode(),
        }

    def _image_point(vector, metadata=None, point_id="p1"):
        meta = {
            "source": "doc.pdf",
            "image": True,
            "image_file": "doc_img_0.png",
        }
        if metadata:
            meta.update(metadata)
        return SimpleNamespace(
            id=point_id,
            vector=vector,
            payload={"metadata": meta},
        )

    def _images(count):
        return [{"image_mime_type": "image/png"} for _ in range(count)]

    async def _run_hook(cat, source, phase_id, findings=None):
        return await plugin.rabbithole_diagnoses_ingestion.function(
            [] if findings is None else findings, source, phase_id, cat
        )

    async def test_hook_signature_and_registration():
        hook = plugin.rabbithole_diagnoses_ingestion
        assert isinstance(hook, CatHook), type(hook)
        assert hook.name == "rabbithole_diagnoses_ingestion", hook.name
        assert hook.priority == 0, hook.priority
        params = list(inspect.signature(hook.function).parameters)
        assert params == ["findings", "source", "phase_id", "cat"], params
        assert inspect.iscoroutinefunction(hook.function), hook.function

    async def test_clean_multimodal_no_findings():
        source = _source()
        files = _files_for(source, _images(2))
        points = [
            _image_point([0.1] * 4, point_id="p1"),
            _image_point([0.2] * 4, point_id="p2"),
        ]
        cat = FakeCat(files, points)
        sentinel = Finding(code="sentinel.code", severity="info", detail="keep me")

        parsing = await _run_hook(cat, source, "parsing_chunking")
        embedding = await _run_hook(cat, source, "embedding", [sentinel])

        assert parsing == [], parsing
        assert embedding == [sentinel], embedding
        assert cat.vector_memory_handler.calls == [
            ("declarative", {"source": "doc.pdf", "image": True}, True),
            ("declarative", {"source": "doc.pdf", "image": True}, True),
        ], cat.vector_memory_handler.calls
        assert cat.file_manager.writes == [], cat.file_manager.writes
        assert cat.vector_memory_handler.writes == [], cat.vector_memory_handler.writes
        assert cat.read_chunks_calls == 0, cat.read_chunks_calls
        assert cat.save_file_calls == 0, cat.save_file_calls
        assert cat.lizard._embedder.embed_images_calls == [], cat.lizard._embedder.embed_images_calls
        assert cat.lizard._embedder.embed_image_calls == [], cat.lizard._embedder.embed_image_calls

    async def test_image_points_missing():
        source = _source()
        files = _files_for(source, _images(2))
        points = [_image_point([0.1] * 4, point_id="p1")]
        cat = FakeCat(files, points)

        parsing = await _run_hook(cat, source, "parsing_chunking")
        embedding = await _run_hook(cat, source, "embedding")

        for findings in (parsing, embedding):
            assert [f.code for f in findings] == ["multimodal.image_points_missing"], findings
            finding = findings[0]
            assert finding.severity == "warning", finding
            assert finding.count == 1, finding
            assert finding.expected == 2, finding
            assert "doc.pdf" in finding.detail, finding.detail

        # Zero image points is the same finding with count 0.
        cat_zero = FakeCat(files, [])
        zero = await _run_hook(cat_zero, source, "embedding")
        assert [f.code for f in zero] == ["multimodal.image_points_missing"], zero
        assert zero[0].count == 0, zero[0]
        assert zero[0].expected == 2, zero[0]

    async def test_image_vector_deferred():
        source = _source()
        files = _files_for(source, _images(3))
        points = [
            _image_point({}, point_id="p1"),
            _image_point(None, point_id="p2"),
            _image_point([], point_id="p3"),
        ]
        cat = FakeCat(files, points)

        embedding = await _run_hook(cat, source, "embedding")
        parsing = await _run_hook(cat, source, "parsing_chunking")

        assert [f.code for f in embedding] == ["multimodal.image_vector_deferred"], embedding
        finding = embedding[0]
        assert finding.severity == "warning", finding
        assert finding.count == 3, finding
        assert "doc.pdf" in finding.detail, finding.detail
        # Deferred vectors are an embedding-phase finding only.
        assert parsing == [], parsing

    async def test_image_payload_leak():
        source = _source()
        files = _files_for(source, _images(2))
        points = [
            _image_point(
                [0.1] * 4,
                metadata={"image_base64": "aGVsbG8="},
                point_id="p1",
            ),
            _image_point(
                [0.2] * 4,
                metadata={
                    "source_chunks": [
                        {"text": "a", "metadata": {"image_base64": "dHdv"}},
                    ],
                },
                point_id="p2",
            ),
        ]
        cat = FakeCat(files, points)

        embedding = await _run_hook(cat, source, "embedding")
        parsing = await _run_hook(cat, source, "parsing_chunking")

        assert [f.code for f in embedding] == ["multimodal.image_payload_leak"], embedding
        finding = embedding[0]
        assert finding.severity == "error", finding
        assert finding.count == 2, finding
        assert "doc.pdf" in finding.detail, finding.detail
        # Payload leaks are an embedding-phase finding only.
        assert parsing == [], parsing

    async def test_non_multimodal_embedder_noop():
        source = _source()
        files = _files_for(source, _images(2))
        points = [
            _image_point(
                {},
                metadata={"image_base64": "aGVsbG8="},
                point_id="p1",
            ),
        ]
        cat = FakeCat(files, points, embedder=FakeTextEmbedder())
        sentinel = Finding(code="sentinel.code", severity="info", detail="keep me")
        incoming = [sentinel]

        assert await ingestion.is_multimodal_embedder_active(cat) is False
        parsing = await _run_hook(cat, source, "parsing_chunking", incoming)
        embedding = await _run_hook(cat, source, "embedding", incoming)

        assert parsing is incoming, parsing
        assert embedding is incoming, embedding
        assert parsing == [sentinel], parsing
        assert embedding == [sentinel], embedding
        assert cat.file_manager.read_calls == [], cat.file_manager.read_calls
        assert cat.vector_memory_handler.calls == [], cat.vector_memory_handler.calls
        assert cat.file_manager.writes == [], cat.file_manager.writes
        assert cat.vector_memory_handler.writes == [], cat.vector_memory_handler.writes

    async def test_phase_not_applicable_noop():
        source = _source()
        files = _files_for(source, _images(2))
        points = [_image_point({}, metadata={"image_base64": "aGVsbG8="})]
        cat = FakeCat(files, points)
        incoming = [Finding(code="sentinel.code", severity="info", detail="keep me")]

        result = await _run_hook(cat, source, "graph_spacy", incoming)

        assert result is incoming, result
        assert cat.file_manager.read_calls == [], cat.file_manager.read_calls
        assert cat.vector_memory_handler.calls == [], cat.vector_memory_handler.calls

    async def test_chat_scoped_uses_episodic_collection():
        source = _source(name="chat.pdf", chat_id="chat1")
        files = _files_for(source, _images(1))
        points = [_image_point([0.1] * 4, metadata={"source": "chat.pdf"})]
        cat = FakeCat(files, points)

        findings = await _run_hook(cat, source, "embedding")

        assert findings == [], findings
        assert cat.vector_memory_handler.calls == [
            ("episodic", {"source": "chat.pdf", "image": True}, True),
        ], cat.vector_memory_handler.calls
        folder = owner_folder("agent", "chat1")
        assert cat.file_manager.read_calls == [
            (folder, os.path.join(FOLDER, f"{source_id('chat.pdf')}.json")),
        ], cat.file_manager.read_calls

    async def test_parsing_chunking_no_images_skips_points():
        source = _source()
        files = _files_for(source, [])
        points = [_image_point({}, metadata={"image_base64": "aGVsbG8="})]
        cat = FakeCat(files, points)

        findings = await _run_hook(cat, source, "parsing_chunking")

        assert findings == [], findings
        assert cat.vector_memory_handler.calls == [], cat.vector_memory_handler.calls

    async def test_read_only_no_writes_no_read_chunks_no_save_file_no_embed_images():
        source = _source()
        files = _files_for(source, _images(2))
        points = [
            _image_point(
                {},
                metadata={"image_base64": "aGVsbG8="},
                point_id="p1",
            ),
        ]
        cat = FakeCat(files, points)

        chunk_calls = []
        originals = {
            name: getattr(chunks, name)
            for name in ("read_chunks", "write_chunks", "write_source_bytes", "delete_all")
        }

        def _forbidden(name):
            def _raise(*args, **kwargs):
                chunk_calls.append(name)
                raise AssertionError(f"diagnose must never call chunks.{name}")

            return _raise

        try:
            for name in originals:
                setattr(chunks, name, _forbidden(name))
            parsing = await _run_hook(cat, source, "parsing_chunking")
            embedding = await _run_hook(cat, source, "embedding")
        finally:
            for name, original in originals.items():
                setattr(chunks, name, original)

        codes = {f.code for f in [*parsing, *embedding]}
        assert codes == {
            "multimodal.image_points_missing",
            "multimodal.image_vector_deferred",
            "multimodal.image_payload_leak",
        }, codes
        assert chunk_calls == [], chunk_calls
        assert cat.file_manager.writes == [], cat.file_manager.writes
        assert cat.vector_memory_handler.writes == [], cat.vector_memory_handler.writes
        assert cat.read_chunks_calls == 0, cat.read_chunks_calls
        assert cat.save_file_calls == 0, cat.save_file_calls
        assert cat.lizard._embedder.embed_images_calls == [], cat.lizard._embedder.embed_images_calls
        assert cat.lizard._embedder.embed_image_calls == [], cat.lizard._embedder.embed_image_calls
        # Only the stored .json payload is read; image bytes are never touched.
        assert all(
            remote_filename.endswith(".json")
            for _, remote_filename in cat.file_manager.read_calls
        ), cat.file_manager.read_calls
        assert all(
            with_vectors is True
            for _, _, with_vectors in cat.vector_memory_handler.calls
        ), cat.vector_memory_handler.calls

    TESTS = [
        value for key, value in dict(globals()).items()
        if key.startswith("test_") and asyncio.iscoroutinefunction(value)
    ]

    async def run_all():
        failed = 0
        for test in TESTS:
            try:
                await test()
                print(f"PASS {test.__name__}")
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_multimodal_diagnosis: {len(TESTS) - failed}/{len(TESTS)} passed")
        return failed

    async def show_non_multimodal():
        source = _source()
        files = _files_for(source, _images(2))
        points = [
            _image_point(
                {},
                metadata={"image_base64": "aGVsbG8="},
                point_id="p1",
            ),
        ]
        cat = FakeCat(files, points, embedder=FakeTextEmbedder())
        parsing = await _run_hook(cat, source, "parsing_chunking")
        embedding = await _run_hook(cat, source, "embedding")
        assert parsing == [], parsing
        assert embedding == [], embedding
        assert cat.file_manager.read_calls == [], cat.file_manager.read_calls
        assert cat.vector_memory_handler.calls == [], cat.vector_memory_handler.calls
        print("non-multimodal parsing_chunking findings:", parsing)
        print("non-multimodal embedding findings:", embedding)
        print("file_manager reads:", cat.file_manager.read_calls)
        print("vector store calls:", cat.vector_memory_handler.calls)
        return 0

    if "--case" in sys.argv:
        case = sys.argv[sys.argv.index("--case") + 1]
        if case == "non-multimodal":
            sys.exit(asyncio.run(show_non_multimodal()))
        raise SystemExit(f"unknown case: {case}")

    sys.exit(1 if asyncio.run(run_all()) else 0)
