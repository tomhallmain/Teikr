"""What is sent to the LLM for one image file."""

from __future__ import annotations

from extensions.llm import ContentPart
from extensions.llm.media import image_part
from lib.pillow_plugins import ensure_pillow_plugins_registered


def media_attachment(media_path: str, client) -> ContentPart:
    """*media_path* as a message part for *client*'s server; the first frame of
    an animated image. Raises LLMUnavailable for an unreadable image."""
    ensure_pillow_plugins_registered()
    # A server on another machine gets no embedded metadata: EXIF can hold the
    # location, and generated images carry their prompt.
    return image_part(
        media_path,
        client.settings.image_max_dim,
        strip_metadata=client.settings.is_remote,
        as_jpeg=client.settings.send_images_as_jpeg,
    )
