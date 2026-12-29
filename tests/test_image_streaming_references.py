"""Reference-based image streaming in build_image_points and the image delete hook (todo 5).

The streaming PDF path carries image entries without bytes in the stored chunks
payload; build_image_points must read one image at a time from `.rabbithole`,
embed it with a one-image ``embed_images`` call, save its derived file and
release the bytes. Deleting the parsing phase must remove saved image files even
when the memory points are already gone.
"""

import os
import types

import pytest
from langchain_core.documents import Document

from cat.core_plugins.base_plugin.file_managers.custom import LocalFileManager
from cat.rabbit_hole import chunks
from cat.plugins.cat_multimodal_ingestion import ingestion
from cat.plugins.cat_multimodal_ingestion import plugin as multimodal_plugin
from cat.services.factory.embedder import MultimodalEmbeddings


class _SpyEmbedder(MultimodalEmbeddings):
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        return [[0.1] * 4 for _ in texts]

    def embed_query(self, text):
        return [0.1] * 4

    def embed_image(self, image):
        return [0.1] * 4

    def embed_images(self, images):
        self.calls.append(list(images))
        return [[0.1] * 4 for _ in images]


class _Files(LocalFileManager):
    def __init__(self, root):
        super().__init__()
        self._root_dir = str(root)


def _write_reference_chunks(files, agent, source, images, chat_id=None):
    chunks.write_chunks(
        files, agent, chat_id, source,
        [Document(page_content="stored text")],
        [
            {"image_bytes": data, "image_mime_type": mime}
            for data, mime in images
        ],
    )


async def test_build_image_points_reads_reference_images_one_at_a_time(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    agent = cheshire_cat.agent_key
    source = "doc.pdf"
    img0, img1 = b"\x89PNG\r\n\x1a\nzero", b"\x89PNG\r\n\x1a\none"
    _write_reference_chunks(files, agent, source, [(img0, "image/png"), (img1, "image/png")])

    read_calls = []
    original_read = files.read_file

    def tracking_read(remote_filename, remote_root_dir=None):
        read_calls.append(os.path.join(remote_root_dir or "", remote_filename))
        return original_read(remote_filename, remote_root_dir)

    monkeypatch.setattr(files, "read_file", tracking_read)
    monkeypatch.setattr(cheshire_cat, "file_manager", files)

    embedder = _SpyEmbedder()

    async def fake_embedder():
        return embedder

    saved = []

    async def fake_save_file(file_bytes, content_type, source_name, chat_id=None):
        saved.append((file_bytes, content_type, source_name, chat_id))

    monkeypatch.setattr(cheshire_cat.lizard, "embedder", fake_embedder)
    monkeypatch.setattr(cheshire_cat, "save_file", fake_save_file)

    entries = [{"image_mime_type": "image/png"}, {"image_mime_type": "image/png"}]
    points = await ingestion.build_image_points(
        cheshire_cat, entries, source=source, source_bytes=None,
        metadata={"custom": "v"}, file_hash="hash", chat_id=None,
    )

    assert len(points) == 2
    assert embedder.calls == [[img0], [img1]], "each image is embedded in its own one-image call"
    assert all(len(call) == 1 for call in embedder.calls)
    expected_names = [
        ingestion.image_file_name(source, index, "image/png", data)
        for index, data in enumerate((img0, img1))
    ]
    assert saved == [
        (img0, "image/png", expected_names[0], None),
        (img1, "image/png", expected_names[1], None),
    ]
    assert [
        os.path.join(agent, chunks.FOLDER, f"{chunks.source_id(source)}.img0"),
        os.path.join(agent, chunks.FOLDER, f"{chunks.source_id(source)}.img1"),
    ] == read_calls
    for point, name in zip(points, expected_names):
        metadata = point.payload["metadata"]
        assert metadata["image"] is True
        assert metadata["image_file"] == name
        assert metadata["source"] == source
        assert metadata["custom"] == "v"
        assert "image_base64" not in metadata and "image_bytes" not in metadata


async def test_streaming_image_point_propagates_page_number(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    agent = cheshire_cat.agent_key
    source = "doc.pdf"
    img0 = b"\x89PNG\r\n\x1a\npage5"
    _write_reference_chunks(files, agent, source, [(img0, "image/png")])
    monkeypatch.setattr(cheshire_cat, "file_manager", files)

    embedder = _SpyEmbedder()

    async def fake_embedder():
        return embedder

    async def fake_save_file(file_bytes, content_type, source_name, chat_id=None):
        return source_name

    monkeypatch.setattr(cheshire_cat.lizard, "embedder", fake_embedder)
    monkeypatch.setattr(cheshire_cat, "save_file", fake_save_file)

    entries = [{
        "image_mime_type": "image/png",
        "metadata": {"page_number": 5, "slide": 3},
    }]
    points = await ingestion.build_image_points(
        cheshire_cat, entries, source=source, source_bytes=None,
        metadata={}, file_hash="hash", chat_id=None,
    )

    assert len(points) == 1
    metadata = points[0].payload["metadata"]
    assert metadata["page_number"] == 5
    assert metadata["page_start"] == 5
    assert metadata["page_end"] == 5
    assert metadata["slide"] == 3


async def test_build_image_points_empty_vectors_streams_reference_entries_without_embedding(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    agent = cheshire_cat.agent_key
    source = "doc.pdf"
    img0, img1 = b"\x89PNG\r\n\x1a\nempty0", b"\x89PNG\r\n\x1a\nempty1"
    _write_reference_chunks(files, agent, source, [(img0, "image/png"), (img1, "image/jpeg")])
    monkeypatch.setattr(cheshire_cat, "file_manager", files)
    monkeypatch.setattr(cheshire_cat.__class__, "lizard", None)

    saved = []

    async def fake_save_file(file_bytes, content_type, source_name, chat_id=None):
        saved.append((file_bytes, content_type, source_name, chat_id))

    monkeypatch.setattr(cheshire_cat, "save_file", fake_save_file)

    entries = [{"image_mime_type": "image/png"}, {"image_mime_type": "image/jpeg"}]
    points = await ingestion.build_image_points(
        cheshire_cat, entries, source=source, source_bytes=None,
        metadata={}, file_hash="hash", chat_id=None, vectors="empty",
    )

    assert len(points) == 2
    assert all(point.vector == {} for point in points)
    assert [entry[0] for entry in saved] == [img0, img1]
    assert [entry[1] for entry in saved] == ["image/png", "image/jpeg"]
    assert [entry[2] for entry in saved] == [
        ingestion.image_file_name(source, 0, "image/png", img0),
        ingestion.image_file_name(source, 1, "image/jpeg", img1),
    ]


async def test_build_image_points_missing_reference_image_raises_clear_error(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    agent = cheshire_cat.agent_key
    source = "doc.pdf"
    _write_reference_chunks(files, agent, source, [(b"\x89PNG\r\n\x1a\nonly", "image/png")])
    files.remove_file(os.path.join(agent, chunks.FOLDER, f"{chunks.source_id(source)}.img0"))
    monkeypatch.setattr(cheshire_cat, "file_manager", files)

    embedder = _SpyEmbedder()

    async def fake_embedder():
        return embedder

    monkeypatch.setattr(cheshire_cat.lizard, "embedder", fake_embedder)

    with pytest.raises(FileNotFoundError, match="image 0"):
        await ingestion.build_image_points(
            cheshire_cat, [{"image_mime_type": "image/png"}], source=source, source_bytes=None,
            metadata={}, file_hash="hash", chat_id=None,
        )


async def test_rabbithole_deletes_source_images_removes_orphaned_saved_files(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    folder = cheshire_cat.agent_key
    source = "doc.pdf"
    derived0 = ingestion.image_file_name(source, 0, "image/png", b"zero")
    derived1 = ingestion.image_file_name(source, 1, "image/jpeg", b"one")
    unrelated = ingestion.image_file_name("other.pdf", 0, "image/png", b"zero")
    files.write_file(b"z", derived0, folder)
    files.write_file(b"o", derived1, folder)
    files.write_file(b"u", unrelated, folder)
    files.write_file(b"src", source, folder)
    files.write_file(b"keep", os.path.join(".rabbithole", "keep"), folder)

    class PurgedHandler:
        async def get_all_tenant_points(self, collection_name, limit, offset, metadata):
            return [], None

    monkeypatch.setattr(cheshire_cat, "file_manager", files)
    monkeypatch.setattr(cheshire_cat, "vector_memory_handler", PurgedHandler())

    result = await multimodal_plugin.rabbithole_deletes_source_images.function(
        source, None, cheshire_cat,
    )

    assert result is None
    assert not files.file_exists(derived0, folder)
    assert not files.file_exists(derived1, folder)
    assert files.file_exists(unrelated, folder)
    assert files.file_exists(source, folder)
    assert os.path.exists(os.path.join(str(tmp_path), folder, chunks.FOLDER, "keep"))


async def test_rabbithole_deletes_source_images_uses_points_and_keeps_other_files(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    folder = cheshire_cat.agent_key
    source = "doc.pdf"
    derived = ingestion.image_file_name(source, 0, "image/png", b"zero")
    legacy = "legacy_custom.png"
    unrelated = ingestion.image_file_name("other.pdf", 0, "image/png", b"zero")
    files.write_file(b"z", derived, folder)
    files.write_file(b"l", legacy, folder)
    files.write_file(b"u", unrelated, folder)

    class Handler:
        async def get_all_tenant_points(self, collection_name, limit, offset, metadata):
            return [types.SimpleNamespace(payload={"metadata": {
                "source": source, "image": True, "image_file": legacy,
            }})], None

    monkeypatch.setattr(cheshire_cat, "file_manager", files)
    monkeypatch.setattr(cheshire_cat, "vector_memory_handler", Handler())

    await multimodal_plugin.rabbithole_deletes_source_images.function(source, None, cheshire_cat)

    assert not files.file_exists(derived, folder)
    assert not files.file_exists(legacy, folder)
    assert files.file_exists(unrelated, folder)


async def test_rabbithole_deletes_source_images_chat_scope_scans_only_the_chat_folder(
    cheshire_cat, monkeypatch, tmp_path,
):
    files = _Files(tmp_path)
    source = "doc.pdf"
    derived = ingestion.image_file_name(source, 0, "image/png", b"zero")
    chat_folder = os.path.join(cheshire_cat.agent_key, "chat-1")
    files.write_file(b"z", derived, chat_folder)
    files.write_file(b"keep", derived, cheshire_cat.agent_key)

    class EmptyHandler:
        async def get_all_tenant_points(self, collection_name, limit, offset, metadata):
            assert collection_name == "episodic"
            return [], None

    monkeypatch.setattr(cheshire_cat, "file_manager", files)
    monkeypatch.setattr(cheshire_cat, "vector_memory_handler", EmptyHandler())

    await multimodal_plugin.rabbithole_deletes_source_images.function(source, "chat-1", cheshire_cat)

    assert not files.file_exists(derived, chat_folder)
    assert files.file_exists(derived, cheshire_cat.agent_key)
