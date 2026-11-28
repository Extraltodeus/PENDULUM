import numpy as np

EXT = (".png", ".jpg", ".jpeg", ".jfif", ".webp", ".avif", ".bmp", ".gif", ".tif", ".tiff")


class ImageError(RuntimeError):
	pass


def to_rgb(im):
	from PIL import Image

	if im.mode == "I" or im.mode.startswith("I;16"):
		im = Image.fromarray((np.asarray(im).astype(np.int64).clip(0, 65535) >> 8).astype(np.uint8))
	return im.convert("RGB")


def load_rgb(path):
	from PIL import Image, UnidentifiedImageError

	try:
		with Image.open(path) as im:
			rgb = to_rgb(im)
	except FileNotFoundError:
		raise ImageError("the file is gone") from None
	except UnidentifiedImageError:
		raise ImageError("not an image, or a format that cannot be read") from None
	except Exception as exc:
		raise ImageError(str(exc) or type(exc).__name__) from exc
	return rgb.width, rgb.height, rgb.tobytes()
