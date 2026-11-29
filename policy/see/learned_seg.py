"""Learned paired live+goal part masks (RC_SEG=<name>): an ONNX U-Net at full resolution, reading the image and its
difference from the reference picture, giving background/bolt/nut/washer labels like the pixel classifier."""
import os

import cv2
import numpy as np

PAD_H = 384


class LearnedSeg:
    def __init__(self, paths):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        paths = paths if isinstance(paths, (list, tuple)) else [paths]
        self.sessions = [ort.InferenceSession(str(p), so, providers=providers) for p in paths]
        self.solo = "solo" in os.path.basename(str(paths[0]))   # trained without the reference picture

    def paired(self, image, reference, roi=None):
        h, w = image.shape[:2]
        pad = PAD_H - h
        img = cv2.copyMakeBorder(image, 0, pad, 0, 0, cv2.BORDER_REPLICATE).astype(np.float32)
        ref = img if self.solo else cv2.copyMakeBorder(reference, 0, pad, 0, 0, cv2.BORDER_REPLICATE).astype(np.float32)
        x = np.concatenate([img / 127.5 - 1, (img - ref) / 127.5], axis=2).transpose(2, 0, 1)[None]
        x = np.ascontiguousarray(x)
        prob = 0
        for sess in self.sessions:   # several models: average their class probabilities
            z = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, :4, :h]
            z = np.exp(z - z.max(0))
            prob = prob + z / z.sum(0)
        labels = prob.argmax(0).astype(np.uint8)
        return labels if roi is None else np.where(roi, labels, 0).astype(np.uint8)

    def predict(self, image, roi=None):
        return self.paired(image, image, roi)
