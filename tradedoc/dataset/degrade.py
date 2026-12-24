"""Controlled scan-like distortions. Every applied parameter is returned for the record."""
import cv2
import numpy as np

DEFAULT_ENABLED = {"rotation": True, "blur": True, "noise": True, "shadow": True,
                   "contrast": True, "jpeg": True, "skew": True}


def degrade(image: np.ndarray, seed: int, enabled: dict | None = None) -> tuple[np.ndarray, dict]:
    enabled = DEFAULT_ENABLED if enabled is None else enabled
    rng = np.random.default_rng(seed)
    out, params = image.copy(), {"seed": seed}
    height, width = out.shape[:2]
    white = (255, 255, 255)
    if enabled.get("skew"):
        shift = float(rng.uniform(0.003, 0.012))
        source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        target = np.float32([[width * shift, 0], [width, height * shift / 2],
                             [width * (1 - shift), height], [0, height * (1 - shift / 2)]])
        out = cv2.warpPerspective(out, cv2.getPerspectiveTransform(source, target), (width, height), borderValue=white)
        params["skew"] = round(shift, 4)
    if enabled.get("rotation"):
        angle = float(rng.uniform(-2.5, 2.5))
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        out = cv2.warpAffine(out, matrix, (width, height), borderValue=white)
        params["rotation_degrees"] = round(angle, 2)
    if enabled.get("contrast"):
        factor = float(rng.uniform(0.5, 0.75))
        out = np.clip((out.astype(np.float32) - 128) * factor + 138, 0, 255).astype(np.uint8)
        params["contrast_factor"] = round(factor, 2)
    if enabled.get("shadow"):
        strength = float(rng.uniform(0.2, 0.45))
        ramp = np.linspace(1.0 - strength, 1.0, width, dtype=np.float32)
        if rng.random() < 0.5:
            ramp = ramp[::-1]
        out = (out * ramp[None, :, None]).astype(np.uint8)
        params["shadow_strength"] = round(strength, 2)
    if enabled.get("blur"):
        sigma = float(rng.uniform(0.6, 1.3))
        out = cv2.GaussianBlur(out, (0, 0), sigma)
        params["blur_sigma"] = round(sigma, 2)
    if enabled.get("noise"):
        std = float(rng.uniform(6, 16))
        noise = rng.normal(0, std, out.shape[:2]).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
        params["noise_std"] = round(std, 1)
    if enabled.get("jpeg"):
        quality = int(rng.integers(35, 70))
        _, buffer = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        params["jpeg_quality"] = quality
    return out, params
