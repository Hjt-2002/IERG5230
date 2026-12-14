import io

from PIL import Image

from vlm_latency.features import extract_image_features


def test_extract_image_features() -> None:
    image = Image.new("RGB", (80, 40), color=(120, 30, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    features, decoded = extract_image_features(buffer.getvalue())
    assert decoded.size == (80, 40)
    assert features["width"] == 80
    assert features["height"] == 40
    assert features["pixel_count"] == 3200
    assert features["file_bytes"] > 0
    assert 0 <= features["brightness_mean"] <= 1
    assert features["entropy"] >= 0

