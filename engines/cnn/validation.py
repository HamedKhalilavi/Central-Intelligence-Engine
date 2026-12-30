"""Validate submitted chart images without claiming CNN inference."""

import base64
from datetime import datetime, timezone
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from engines.status import unavailable


def analyze_image(encoded):
    if not encoded:
        return unavailable('cnn', 'No chart image supplied; model is untrained.')
    try:
        raw = base64.b64decode(encoded.split(',')[-1], validate=True)
        if len(raw) > 5_000_000:
            raise ValueError('Image exceeds 5 MB')
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError('Image dimensions too large')
            image.verify()
        return unavailable('cnn', 'Image validated; CNN is untrained and produces no detections.')
    except (ValueError, UnidentifiedImageError, OSError):
        return unavailable('cnn', 'Invalid or oversized image; no analysis performed.')
