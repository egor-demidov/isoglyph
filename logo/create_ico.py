from PIL import Image

img = Image.open("logo_no_text_1024.png").convert("RGBA")

# Ensure the source is square before resizing
img.save(
    "isoglyph.ico",
    format="ICO",
    sizes=[
        (16, 16),
        (24, 24),
        (32, 32),
        (48, 48),
        (64, 64),
        (128, 128),
        (256, 256),
    ],
)