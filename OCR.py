import numpy as np
import easyocr
import os
import logging
import time
from PIL import Image, ImageDraw
from simple_lama_inpainting import SimpleLama


logging.basicConfig(
    level=logging.DEBUG,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


READER = easyocr.Reader(['en'], gpu=False, verbose=False)  


class TextRemover:
    def __init__(self, image_path, max_size=1280):
        self.image_path = image_path
        self.max_size = max_size
        self.reader = READER 

        base = os.path.splitext(os.path.basename(image_path))[0]
        self.inpaint_output = f"{base}_inpainted.png"

    def load_image(self):
        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"Image not found: {self.image_path}")

        image = Image.open(self.image_path).convert("RGB")

        # Resize if larger than max_size
        w, h = image.size
        if max(w, h) > self.max_size:
            scale = self.max_size / max(w, h)
            new_size = (int(w * scale), int(h * scale))
            image = image.resize(new_size, Image.LANCZOS)
        return image

    def enhance_image(self, image):
        gray = image.convert("L")
        return np.array(gray)

    def detect_text(self, gray_image):
        return self.reader.readtext(gray_image)

    def create_mask(self, image, results, padding=5):
        mask = Image.new("L", image.size, 0) 
        draw = ImageDraw.Draw(mask)

        for (bbox, _, _) in results:
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x1 = max(0, min(xs) - padding)
            y1 = max(0, min(ys) - padding)
            x2 = min(image.size[0], max(xs) + padding)
            y2 = min(image.size[1], max(ys) + padding)
            draw.rectangle([x1, y1, x2, y2], fill=255)

        return mask

    def inpaint_image(self, image, mask):
        inpainter = SimpleLama()
        return inpainter(image, mask)

    def run(self):
        image = self.load_image()
        gray_image = self.enhance_image(image)
        results = self.detect_text(gray_image)

        logger.info(f"Detected text regions: {len(results)}")

        mask = self.create_mask(image, results)  # Keep in memory only
        inpainted = self.inpaint_image(image, mask)
        inpainted.save(self.inpaint_output)
        logger.info(f"Inpainted image saved: {self.inpaint_output}")


def main():
    remover = TextRemover(
        image_path='8.jpg',
        max_size=1280
    )
    try:
        start_time = time.perf_counter()

        remover.run()

        end_time = time.perf_counter()
        runtime = end_time - start_time
        print(f"\nTotal runtime: {runtime:.2f} seconds")

    except Exception as e:
        logger.error(f"Error: {e}")


if __name__ == "__main__":
    main()
