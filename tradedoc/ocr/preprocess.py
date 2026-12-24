"""Configurable OpenCV preprocessing. Each strategy is a named list of steps."""
import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the page background to remove shadows."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]))
    return cv2.divide(gray, background, scale=255)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(gray, 3)


def denoise_nlm(gray: np.ndarray) -> np.ndarray:
    """Non-local means: slower than a median filter but keeps thin character strokes."""
    return cv2.fastNlMeansDenoising(gray, None, 12, 7, 21)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    low, high = np.percentile(gray, (1, 99))
    if high - low < 10:
        return gray
    return np.clip((gray.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)


def estimate_skew(gray: np.ndarray) -> float:
    """Find the rotation (degrees) that makes text rows sharpest (projection profile)."""
    small = cv2.resize(gray, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)
    binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    height, width = binary.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-4, 4.01, 0.25):
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(angle), 1.0)
        rows = cv2.warpAffine(binary, matrix, (width, height), flags=cv2.INTER_NEAREST).sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(rows) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def deskew(gray: np.ndarray) -> np.ndarray:
    angle = estimate_skew(gray)
    if abs(angle) < 0.2:
        return gray
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=255)


def remove_lines(gray: np.ndarray) -> np.ndarray:
    """Erase long table borders, which disrupt Tesseract's page segmentation."""
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 15)
    mask = np.zeros_like(gray)
    for size in ((70, 1), (1, 55)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
        mask = cv2.bitwise_or(mask, cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel))
    result = gray.copy()
    result[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 255
    return result


def otsu(gray: np.ndarray) -> np.ndarray:
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)


def upscale(gray: np.ndarray) -> np.ndarray:
    """Enlarge small uploads; leaves 200-DPI pages unchanged."""
    if gray.shape[1] >= 1400:
        return gray
    scale = 1600 / gray.shape[1]
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


STRATEGIES = {
    "none": [],
    "basic": [upscale, normalize_illumination, denoise, enhance_contrast, deskew],
    "median": [upscale, normalize_illumination, denoise, enhance_contrast, deskew, remove_lines],
    "standard": [upscale, normalize_illumination, denoise_nlm, enhance_contrast, deskew, remove_lines],
    "otsu": [upscale, normalize_illumination, denoise, deskew, remove_lines, otsu],
    "adaptive": [upscale, denoise, deskew, adaptive, remove_lines],
}


def preprocess(image: np.ndarray, strategy: str = "standard") -> np.ndarray:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown preprocessing strategy: {strategy}")
    result = to_gray(image)
    for step in STRATEGIES[strategy]:
        result = step(result)
    return result
