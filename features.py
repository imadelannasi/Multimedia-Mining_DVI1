# features.py
import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ====================================================
# 🔹 UNIVERSAL IMAGE LOADER (supports GIF, PNG, JPG...)
# ====================================================
def read_image_any_format(image_path):
    """
    Reads an image as a grayscale numpy array.
    Falls back to Pillow for unsupported formats like GIF.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            pil_img = Image.open(image_path).convert("L")
            img = np.array(pil_img)
        except Exception as e:
            raise ValueError(f"Could not read image: {image_path} ({e})")
    return img


# ====================================================
# 🔸 SHAPE DESCRIPTORS (Formes)
# ====================================================
def extract_forme_features(image_path):
    """Extract robust shape features using Hu Moments + normalized Fourier descriptors."""
    img = read_image_any_format(image_path)

    # Threshold for binary contour extraction
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        raise ValueError(f"No contours found in {image_path}")

    # Take the largest contour
    contour = max(contours, key=cv2.contourArea)
    contour = contour.squeeze()

    # --- Hu Moments (translation, rotation & scale invariant)
    moments = cv2.moments(contour)
    hu = cv2.HuMoments(moments).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)  # log scale for stability

    # --- Fourier Descriptors (normalized)
    contour_complex = contour[:, 0] + 1j * contour[:, 1]
    fourier = np.fft.fft(contour_complex)
    fourier = np.abs(fourier[:20])  # keep first 20 low-frequency terms
    fourier = fourier / (np.max(fourier) + 1e-8)

    # Combine Hu (strong) + Fourier (weaker)
    combined = np.concatenate([0.7 * hu, 0.3 * fourier])

    return {"features": combined.tolist()}


# ====================================================
# 🔸 TEXTURE DESCRIPTORS (Textures)
# ====================================================
def extract_texture_features(image_path):
    """Extract texture features using Gabor filters and Tamura-like measures."""
    img = read_image_any_format(image_path)
    img = cv2.resize(img, (256, 256))

    # --- Gabor filters ---
    gabor_features = []
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for sigma in (1, 3):
            kernel = cv2.getGaborKernel((21, 21), sigma, theta, 10, 0.5)
            fimg = cv2.filter2D(img, cv2.CV_32F, kernel)
            gabor_features.extend([fimg.mean(), fimg.var()])

    # --- Tamura-like measures ---
    # 1. Coarseness (variance of local mean)
    mean = cv2.blur(img, (5, 5))
    coarseness = np.var(mean)

    # 2. Contrast
    contrast = img.std()

    # 3. Directionality (orientation histogram)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)
    angles = np.arctan2(gy, gx)
    hist, _ = np.histogram(angles, bins=16, range=(-np.pi, np.pi))
    hist = hist / (hist.sum() + 1e-8)

    # Combine texture features
    texture_vector = np.concatenate([
        np.array(gabor_features),
        [coarseness, contrast],
        hist
    ])

    return {"features": texture_vector.tolist()}
