"""Make synthetic test photos: sharp, blurry, dark, tiny item, low resolution. Usage: python scripts/make_test_photos.py data/test_photos"""
import sys, cv2, numpy as np
out = sys.argv[1]
rng = np.random.default_rng(0)

def scene(item_frac):
    """1600x1200 'room' (grey wall, textured floor) with a blue 'chair' covering ~item_frac of the frame."""
    h, w = 1200, 1600
    img = np.full((h, w, 3), (200, 205, 210), np.uint8)
    img[800:] = (90, 120, 160)                                   # floor
    img[800:] = cv2.add(img[800:], rng.integers(0, 40, (400, w, 3), dtype=np.uint8))  # floor grain
    side = int((item_frac * h * w) ** 0.5)
    x0, y0 = (w - side) // 2, 850 - side
    cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), (160, 70, 30), -1)            # seat/back (BGR blue)
    for i in range(0, side, max(side // 12, 2)):                                       # fabric stripes = sharp edges
        cv2.line(img, (x0 + i, y0), (x0 + i, y0 + side), (120, 40, 10), 2)
    return img

sharp = scene(0.25)
cv2.imwrite(f"{out}/sharp.jpg", sharp)
cv2.imwrite(f"{out}/blurry.jpg", cv2.GaussianBlur(sharp, (0, 0), 6))
cv2.imwrite(f"{out}/dark.jpg", (sharp * 0.12).astype(np.uint8))
cv2.imwrite(f"{out}/tiny_item.jpg", scene(0.01))
cv2.imwrite(f"{out}/low_res.jpg", cv2.resize(sharp, (320, 240)))
print("ok")
