"""Characterization of the multimodal image behavior streaming must preserve (todo 5).

Pins the non-PDF image-point path, the whole-image source semantics and the
file-manager delete cascade on unchanged code. These tests must pass before and
after the reference-based image streaming change.
"""

import os
import types

from cat.plugins.cat_multimodal_ingestion import ingestion
from cat.plugins.cat_multimodal_ingestion import plugin as multimodal_plugin
from cat.services.factory.embedder import MultimodalEmbeddings


class _RecordingEmbedder(MultimodalEmbeddings):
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


def _image_payload(data: bytes, mime: str) -> dict:
    return {"image_bytes": data, "image_mime_type": mime}


async def test_characterization_non_pdf_build_image_points_embeds_saves_and_builds_points(
    cheshire_cat, monkeypatch,
):
    embedder = _RecordingEmbedder()
    saved = []

    async def fake_embedder():
        return embedder

    async def fake_save_file(file_bytes, content_type, source, chat_id=None):
        saved.append((file_bytes, content_type, source, chat_id))

    monkeypatch.setattr(cheshire_cat.lizard, "embedder", fake_embedder)
    monkeypatch.setattr(cheshire_cat, "save_file", fake_save_file)

    images = [_image_payload(b"IMG0", "image/png"), _image_payload(b"IMG1", "image/jpeg")]
    points = await ingestion.build_image_points(
        cheshire_cat, images, source="doc.pdf", source_bytes=None,
        metadata={"custom": "v"}, file_hash="hash", chat_id=None,
    )

    assert len(points) == 2
    assert [img for call in embedder.calls for img in call] == [b"IMG0", b"IMG1"]
    expected_names = [
        ingestion.image_file_name("doc.pdf", index, img["image_mime_type"], img["image_bytes"])
        for index, img in enumerate(images)
    ]
    assert [entry[2] for entry in saved] == expected_names
    assert [entry[0] for entry in saved] == [b"IMG0", b"IMG1"]
    assert [entry[1] for entry in saved] == ["image/png", "image/jpeg"]
    assert all(entry[3] is None for entry in saved)

    for point, name in zip(points, expected_names):
        metadata = point.payload["metadata"]
        assert metadata["image"] is True
        assert metadata["image_file"] == name
        assert metadata["source"] == "doc.pdf"
        assert metadata["hash"] == "hash"
        assert metadata["custom"] == "v"
        assert "image_base64" not in metadata
        assert point.vector == [0.1] * 4


async def test_characterization_image_source_keeps_whole_image_semantics(cheshire_cat, monkeypatch):
    embedder = _RecordingEmbedder()
    saved = []

    async def fake_embedder():
        return embedder

    async def fake_save_file(file_bytes, content_type, source, chat_id=None):
        saved.append((file_bytes, content_type, source, chat_id))

    monkeypatch.setattr(cheshire_cat.lizard, "embedder", fake_embedder)
    monkeypatch.setattr(cheshire_cat, "save_file", fake_save_file)

    source_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 16
    crops = [_image_payload(b"crop1", "image/jpeg"), _image_payload(b"crop2", "image/jpeg")]
    points = await ingestion.build_image_points(
        cheshire_cat, crops, source="photo.jpeg", source_bytes=source_bytes,
        metadata={}, file_hash=None, chat_id=None,
    )

    assert len(points) == 1
    assert points[0].payload["metadata"]["image_file"] == "photo.jpeg"
    assert points[0].payload["metadata"]["source"] == "photo.jpeg"
    assert [img for call in embedder.calls for img in call] == [source_bytes]
    assert saved == []


async def test_characterization_before_file_manager_file_delete_removes_point_image_files(
    cheshire_cat, monkeypatch,
):
    removed = []
    queries = []

    class FakeHandler:
        async def get_all_tenant_points(self, collection_name, limit, offset, metadata):
            queries.append((collection_name, limit, offset, metadata))
            point = types.SimpleNamespace(payload={"metadata": {
                "source": "test.txt", "image": True, "image_file": "test_img_0_abcd1234.png",
            }})
            return [point], None

    class FakeFileManager:
        def remove_file(self, file_path):
            removed.append(file_path)
            return True

    monkeypatch.setattr(cheshire_cat, "vector_memory_handler", FakeHandler())
    monkeypatch.setattr(cheshire_cat, "file_manager", FakeFileManager())

    await multimodal_plugin.before_file_manager_file_delete.function("test.txt", "agent", cheshire_cat)

    assert queries == [("declarative", 100, None, {"source": "test.txt", "image": True})]
    assert removed == [os.path.join(cheshire_cat.agent_key, "test_img_0_abcd1234.png")]
