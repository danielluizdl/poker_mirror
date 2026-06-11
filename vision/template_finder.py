"""
Localiza elementos visuais na tela usando template matching (cv2.matchTemplate).

Suporta múltiplas variantes por template: além de `name.png`, carrega
`name_v1.png`, `name_v2.png`, ... geradas pela ferramenta de calibração.
O find/find_all retorna a melhor correspondência entre todas as variantes.
"""
import cv2
import numpy as np
from pathlib import Path

TEMPLATES_DIR = Path("templates")


class TemplateFinder:
    def __init__(self, threshold: float = 0.80):
        self.threshold = threshold
        self._cache: dict[str, list[np.ndarray]] = {}

    def _load_all(self, name: str) -> list[np.ndarray]:
        """Carrega o template principal e todas as variantes _v1, _v2, ..."""
        if name in self._cache:
            return self._cache[name]

        variants: list[np.ndarray] = []

        def _read(stem: str) -> np.ndarray | None:
            path = TEMPLATES_DIR / f"{stem}.png"
            if not path.exists():
                return None
            img = cv2.imread(str(path))
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img is not None else None

        primary = _read(name)
        if primary is not None:
            variants.append(primary)

        i = 1
        while True:
            v = _read(f"{name}_v{i}")
            if v is None:
                break
            variants.append(v)
            i += 1

        self._cache[name] = variants
        return variants

    def _match(self, gray: np.ndarray, name: str) -> np.ndarray | None:
        """
        Roda matchTemplate com todas as variantes e retorna o mapa de scores
        máximos pixel a pixel. Retorna None se não há templates.
        """
        variants = self._load_all(name)
        if not variants:
            return None

        score_map: np.ndarray | None = None
        for tmpl in variants:
            if tmpl.shape[0] > gray.shape[0] or tmpl.shape[1] > gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            if score_map is None:
                score_map = res
            else:
                # Redimensiona se variantes têm tamanhos diferentes
                if res.shape != score_map.shape:
                    res = cv2.resize(res, (score_map.shape[1], score_map.shape[0]))
                np.maximum(score_map, res, out=score_map)

        return score_map

    def find(self, frame: np.ndarray, name: str) -> tuple[int, int, int, int] | None:
        """Retorna (x, y, w, h) da melhor ocorrência ou None."""
        variants = self._load_all(name)
        if not variants:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best_score = -1.0
        best_loc   = None
        best_size  = (0, 0)

        for tmpl in variants:
            if tmpl.shape[0] > gray.shape[0] or tmpl.shape[1] > gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best_score:
                best_score = score
                best_loc   = loc
                best_size  = (tmpl.shape[1], tmpl.shape[0])

        if best_score >= self.threshold and best_loc is not None:
            return (best_loc[0], best_loc[1], best_size[0], best_size[1])
        return None

    def find_all(self, frame: np.ndarray, name: str) -> list[tuple[int, int, int, int]]:
        """Retorna todas as ocorrências acima do threshold, dedupadas por NMS."""
        variants = self._load_all(name)
        if not variants:
            return []

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = []

        for tmpl in variants:
            if tmpl.shape[0] > gray.shape[0] or tmpl.shape[1] > gray.shape[1]:
                continue
            h, w = tmpl.shape
            res  = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= self.threshold)
            boxes.extend((int(x), int(y), w, h) for x, y in zip(xs, ys))

        return _nms(boxes)

    def crop_right_of(self, frame: np.ndarray, name: str,
                      offset_x: int, width: int, height: int) -> np.ndarray | None:
        """
        Encontra o template e retorna o recorte logo à direita dele.
        Útil para ler o valor que aparece depois de um rótulo (ex: "Pote Total :").
        """
        loc = self.find(frame, name)
        if loc is None:
            return None
        x, y, tw, th = loc
        rx = x + tw + offset_x
        ry = y + (th - height) // 2
        crop = frame[ry:ry + height, rx:rx + width]
        return crop if crop.size > 0 else None

    def available(self) -> list[str]:
        """Lista os templates primários salvos (sem variantes)."""
        return [p.stem for p in TEMPLATES_DIR.glob("*.png")
                if "_v" not in p.stem]

    def invalidate_cache(self):
        self._cache.clear()


def _nms(boxes: list, overlap: float = 0.4) -> list:
    """Remove caixas sobrepostas (non-maximum suppression simples)."""
    kept = []
    for box in sorted(boxes, key=lambda b: b[0]):
        skip = False
        for k in kept:
            ix = min(box[0] + box[2], k[0] + k[2]) - max(box[0], k[0])
            iy = min(box[1] + box[3], k[1] + k[3]) - max(box[1], k[1])
            if ix > 0 and iy > 0 and (ix * iy) / (box[2] * box[3]) > overlap:
                skip = True
                break
        if not skip:
            kept.append(box)
    return kept
