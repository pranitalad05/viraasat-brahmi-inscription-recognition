import cv2
import numpy as np


class BrahmiPreprocessor:
    def __init__(self, clip_limit=3.0, tile_grid_size=(8, 8)):
        """
        Preprocessing pipeline optimized for weathered, degraded stone inscriptions.
        """
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def _apply_nms(self, boxes, overlap_thresh=0.15):
        """
        Suppresses redundant or nested bounding boxes caused by stone surface cracks.
        Lower overlap_thresh (0.15) aggressively merges overlapping sub-boxes on a single glyph.
        """
        if len(boxes) == 0:
            return []

        boxes_coords = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes])
        pick = []

        x1 = boxes_coords[:, 0]
        y1 = boxes_coords[:, 1]
        x2 = boxes_coords[:, 2]
        y2 = boxes_coords[:, 3]

        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        idxs = np.argsort(y2)

        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)

            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])

            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)

            overlap = (w * h) / area[idxs[:last]]
            idxs = np.delete(
                idxs,
                np.concatenate(([last], np.where(overlap > overlap_thresh)[0])),
            )

        return [boxes[p] for p in pick]

    def process(self, image, min_area=650, max_area=12000):
        """
        Enhances degraded stone inscriptions and isolates clean character bounding boxes.

        Args:
            image (numpy.ndarray): Input RGB or BGR image.
            min_area (int): Minimum pixel area threshold to filter stone surface noise.
            max_area (int): Maximum pixel area threshold to filter merged sections.

        Returns:
            cleaned (numpy.ndarray): Binary thresholded image mask.
            filtered_boxes (list): Deduplicated character bounding boxes [(x, y, w, h), ...].
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
        )
        enhanced = clahe.apply(gray)

        denoised = cv2.bilateralFilter(
            enhanced, d=7, sigmaColor=50, sigmaSpace=50
        )

        thresh = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=11,
            C=4,
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        raw_boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h
                if 0.30 <= aspect_ratio <= 1.8:
                    raw_boxes.append((x, y, w, h))

        filtered_boxes = self._apply_nms(raw_boxes, overlap_thresh=0.15)

        return cleaned, filtered_boxes