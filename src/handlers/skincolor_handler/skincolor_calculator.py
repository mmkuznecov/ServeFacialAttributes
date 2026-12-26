"""Apparent L* and h*, adapted from Thong, Joniak & Xiang (ICCV 2023), supplement S2.

Input is sRGB under the photographed lighting. See docs/skin-color.md for
the deviations from the authors' reference estimator and quality limits.
"""

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans


class InsufficientSkin(ValueError):
    """The mask does not support a meaningful hue measurement."""


class SkinColorPredictor:
    min_pixels = 32
    max_samples = 32768

    @staticmethod
    def get_hue(a_values, b_values):
        return np.degrees(np.arctan2(b_values, a_values)) % 360

    @staticmethod
    def mode_hist(x, bins="sturges"):
        if np.ptp(x) < 1e-6:
            return float(np.mean(x))
        hist, edges = np.histogram(x, bins=bins)
        i = hist.argmax()
        return float((edges[i] + edges[i + 1]) / 2)

    @staticmethod
    def clustering(x, n_clusters=5, random_state=2021):
        # Avoid duplicate centroids for flat fields and quantized images.
        k = min(n_clusters, len(np.unique(np.round(x, 4), axis=0)))
        # Seed by luminance quantiles so the partition does not start from
        # different random pixels after a small photometric change.
        centers = np.tile(np.median(x, axis=0), (k, 1))
        centers[:, 0] = np.quantile(x[:, 0], (np.arange(k) + 0.5) / k)
        if len(np.unique(centers[:, 0])) < k:
            model = KMeans(n_clusters=k, n_init=5, random_state=random_state)
        else:
            model = KMeans(n_clusters=k, init=centers, n_init=1, random_state=random_state)
        return model.fit_predict(x), model

    def _angles(self, lab):
        angles = self.get_hue(lab[:, 1], lab[:, 2])
        # Center the cut opposite the circular mean so 359 and 1 stay neighbors.
        origin = np.angle(np.exp(1j * np.radians(angles)).mean(), deg=True)
        return origin + (angles - origin + 180) % 360 - 180

    def get_scalar_values(self, skin_smoothed_lab, labels, topk=3, *, include_rgb=True):
        lab = skin_smoothed_lab
        groups, counts = np.unique(labels, return_counts=True)
        columns = dict(lum=lab[:, 0], hue=self._angles(lab))
        if include_rgb:
            rgb = lab2rgb(lab)
            columns.update(red=rgb[:, 0], green=rgb[:, 1], blue=rgb[:, 2])
        # Median is less sensitive to a jump of the histogram peak between bins.
        representatives = {
            key: np.array([np.median(values[labels == group]) for group in groups])
            for key, values in columns.items()
        }
        idx = np.argsort(-representatives["lum"], kind="stable")[:topk]
        weights = counts[idx]
        result = {}
        for key, values in representatives.items():
            values = values[idx]
            if key == "hue":
                vector = np.average(np.exp(1j * np.radians(values)), weights=weights)
                if abs(vector) < 1e-6:
                    raise InsufficientSkin("ambiguous hue")
                mean = np.angle(vector, deg=True) % 360
                delta = (values - mean + 180) % 360 - 180
            else:
                mean = np.average(values, weights=weights)
                delta = values - mean
            result[key] = float(mean)
            result[key + "_std"] = float(np.sqrt(np.average(delta**2, weights=weights)))
        return result

    def get_skin_values(self, img, mask, n_clusters=5, *, include_rgb=True):
        img, mask = np.asarray(img), np.asarray(mask)
        if img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
            raise ValueError("expected HxWx3 uint8 sRGB")
        if mask.shape != img.shape[:2]:
            raise ValueError("expected a matching single-channel class or binary mask")
        # Class 1 is skin in CelebAMask-HQ. Support binary PNGs as well.
        skin = mask == 1
        if not skin.any() and np.isin(mask, (0, 255)).all():
            skin = mask == 255
        total = int(skin.sum())
        if total < self.min_pixels:
            raise InsufficientSkin("too few skin pixels")

        # Normalized convolution prevents background bleeding into the skin.
        weights = skin.astype(np.float64)
        smooth = cv2.GaussianBlur(img.astype(np.float64) * weights[..., None], (9, 9), 1)
        denom = cv2.GaussianBlur(weights, (9, 9), 1)
        pixels = smooth[skin] / (255 * denom[skin, None])
        lab = rgb2lab(np.clip(pixels, 0, 1)).astype(np.float64)
        lab = lab[np.hypot(lab[:, 1], lab[:, 2]) >= 2.0]
        if len(lab) < self.min_pixels:
            raise InsufficientSkin("too few chromatic pixels")
        # Robust circular residuals reject a minority of conflicting colors
        # without assuming a particular hue or clipping at the red boundary.
        angles = self._angles(lab)
        distance = np.abs((angles - np.median(angles) + 180) % 360 - 180)
        limit = max(25.0, 3.5 * 1.4826 * np.median(distance))
        lab = lab[distance <= limit]
        usable = len(lab)
        if usable < self.min_pixels:
            raise InsufficientSkin("too few chromatic pixels")
        if usable > self.max_samples:
            idx = np.random.default_rng(2021).choice(usable, self.max_samples, replace=False)
            lab = lab[idx]
        features = np.column_stack((lab[:, 0], self._angles(lab)))
        labels, _ = self.clustering(features, n_clusters)
        return {
            **self.get_scalar_values(lab, labels, include_rgb=include_rgb),
            "skin_pixels": total,
            "usable_pixels": usable,
            "sampled_pixels": len(lab),
            "clusters": len(np.unique(labels)),
        }

    def predict(self, image, mask, *, return_raw_values=False):
        result = self.get_skin_values(image, mask, include_rgb=False)
        if return_raw_values:
            selected = np.asarray(mask) == 1
            if not selected.any():
                selected = np.asarray(mask) == 255
            lab = rgb2lab(np.asarray(image)[selected])
            result.update(a_values=lab[:, 1], b_values=lab[:, 2])
        return result
