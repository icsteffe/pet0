"""Shared fixtures: a tiny fake photo set, so no test needs the private data."""

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def photo_root(tmp_path):
    """cat_sunny (orange-ish), cat_nui (grey-ish), cat_together; 2 near-duplicates."""
    rng = np.random.default_rng(0)
    root = tmp_path / "personal"
    colours = {
        "cat_sunny": (200, 120, 40),
        "cat_nui": (90, 90, 100),
        "cat_together": (150, 100, 70),
    }
    counts = {"cat_sunny": 12, "cat_nui": 12, "cat_together": 3}
    for folder, colour in colours.items():
        (root / folder).mkdir(parents=True)
        for i in range(counts[folder]):
            base = rng.integers(0, 255, (48, 64, 3))  # a distinct random pattern per photo
            img = (0.5 * base + 0.5 * np.array(colour)).astype(np.uint8)
            Image.fromarray(img).save(root / folder / f"{i:02d}.jpg")
    # a re-saved copy with slight noise = same burst/group, different bytes
    img = np.asarray(Image.open(root / "cat_sunny" / "00.jpg")).astype(int)
    img = np.clip(img + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    Image.fromarray(img).save(root / "cat_sunny" / "00_copy.jpg", quality=80)
    return root
