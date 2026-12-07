import json, re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def _dets(raw):
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return []
    if isinstance(data, dict):
        for k in ("detections", "results", "items", "data"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            data = []
    return data if isinstance(data, list) else []


def _poly(d):
    p = d.get("polygon") or d.get("points")
    if not p:
        b = d.get("bbox") or d.get("box")
        if b and len(b) == 4 and not isinstance(b[0], (list, tuple)):
            x1, y1, x2, y2 = b
            p = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    if not p:
        return None
    try:
        return [(float(a[0]), float(a[1])) for a in p]
    except Exception:
        return None


def _score(d):
    for k in ("score", "confidence", "conf", "rec_score", "det_score"):
        if k in d:
            try:
                return float(d[k])
            except Exception:
                pass
    return 1.0


def _text(d):
    for k in ("text", "txt", "rec_text", "content"):
        if k in d and isinstance(d[k], str):
            return d[k]
    return ""


class GarmentTextMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "detections_json": ("STRING", {"forceInput": True}),
                "person_mask": ("MASK",),
                "min_score": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_alnum_chars": ("INT", {"default": 3, "min": 1, "max": 50}),
                "min_inside_person": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
                "max_area_fraction": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "padding": ("INT", {"default": 16, "min": 0, "max": 200}),
            }
        }

    RETURN_TYPES = ("MASK", "INT")
    RETURN_NAMES = ("text_mask", "kept_count")
    FUNCTION = "run"
    CATEGORY = "mask"

    def run(self, image, detections_json, person_mask, min_score, min_alnum_chars,
            min_inside_person, max_area_fraction, padding):
        B, H, W = image.shape[0], image.shape[1], image.shape[2]
        pm = person_mask
        if pm.dim() == 2:
            pm = pm.unsqueeze(0)
        if pm.shape[-2:] != (H, W):
            pm = F.interpolate(pm.unsqueeze(1).float(), size=(H, W), mode="nearest").squeeze(1)
        person = (pm[0].cpu().numpy() > 0.5)

        canvas = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(canvas)
        kept = 0
        for d in _dets(detections_json):
            if not isinstance(d, dict):
                continue
            poly = _poly(d)
            if not poly or len(poly) < 3:
                continue
            if _score(d) < min_score:
                continue
            t = _text(d)
            alnum = len(re.findall(r"[^\W_]", t, flags=re.UNICODE))
            if alnum < min_alnum_chars or alnum / max(len(t.strip()), 1) < 0.5:
                continue
            tmp = Image.new("L", (W, H), 0)
            ImageDraw.Draw(tmp).polygon(poly, fill=255)
            region = np.array(tmp) > 127
            area = region.sum()
            if area == 0 or area / float(W * H) > max_area_fraction:
                continue
            if (region & person).sum() / float(area) < min_inside_person:
                continue
            draw.polygon(poly, fill=255)
            kept += 1

        m = torch.from_numpy(np.array(canvas).astype(np.float32) / 255.0)[None, None]
        if padding > 0 and kept > 0:
            k = padding * 2 + 1
            m = F.max_pool2d(m, kernel_size=k, stride=1, padding=padding)
        m = m[:, 0]
        if B > 1:
            m = m.repeat(B, 1, 1)
        return (m, kept)


NODE_CLASS_MAPPINGS = {"GarmentTextMask": GarmentTextMask}
NODE_DISPLAY_NAME_MAPPINGS = {"GarmentTextMask": "Garment Text Mask (filtered OCR)"}
