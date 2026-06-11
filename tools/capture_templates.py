"""
Ferramenta para capturar templates visuais do GGPoker.

Abre o frame completo com as 4 mesas visíveis. Arraste para selecionar
um elemento em qualquer mesa, pressione S para salvar.

Uso:
  python tools/capture_templates.py video.mp4
  python tools/capture_templates.py frame.png

Templates sugeridos:
  pot_label       — o texto "Pote Total :" (sem o valor)
  dealer_btn      — o botão "D" do dealer
  sb_label        — chip de small blind
  bb_label        — chip de big blind
  str_label       — chip de straddle (mesmo visual que SB/BB, valor "2 BB")
"""
import cv2
import sys
import numpy as np
from pathlib import Path

TEMPLATES_DIR = Path("templates")
TEMPLATES_DIR.mkdir(exist_ok=True)

SUGGESTED = [
    "pot_label",
    "dealer_btn",
    "sb_label",
    "bb_label",
    "str_label",
]


class TemplateCapturer:
    def __init__(self, image_path: str):
        self.img = self._load_image(image_path)
        if self.img is None:
            raise FileNotFoundError(f"Não conseguiu abrir: {image_path}")

        h, w = self.img.shape[:2]
        self.scale = min(1.0, 1600 / w)
        self.disp  = cv2.resize(self.img, None, fx=self.scale, fy=self.scale)

        self.start:    tuple | None = None
        self.end:      tuple | None = None
        self.drawing:  bool         = False
        self.name:     str          = SUGGESTED[0]
        self.name_idx: int          = 0
        self.message:  str          = ""

        self.WIN = "Poker Mirror — Capturar Templates"
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, int(w * self.scale) + 260, int(h * self.scale))
        cv2.setMouseCallback(self.WIN, self._mouse)

    @staticmethod
    def _load_image(path: str) -> np.ndarray | None:
        if path.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
            cap = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 10)
            ret, frame = cap.read()
            cap.release()
            return frame if ret else None
        return cv2.imread(path)

    def _mouse(self, event, x, y, flags, _):
        if x > self.disp.shape[1]:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = self.end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.end = (x, y)

    def _save(self):
        if not (self.start and self.end):
            self.message = "Selecione uma região primeiro"
            return
        s = self.scale
        x1 = int(min(self.start[0], self.end[0]) / s)
        y1 = int(min(self.start[1], self.end[1]) / s)
        x2 = int(max(self.start[0], self.end[0]) / s)
        y2 = int(max(self.start[1], self.end[1]) / s)
        crop = self.img[y1:y2, x1:x2]
        if crop.size == 0 or (x2 - x1) < 5 or (y2 - y1) < 5:
            self.message = "Região muito pequena — tente novamente"
            return
        path = TEMPLATES_DIR / f"{self.name}.png"
        cv2.imwrite(str(path), crop)
        self.message = f"Salvo: {path.name}  ({x2-x1}x{y2-y1}px)"
        self.start = self.end = None
        if self.name in SUGGESTED:
            idx = SUGGESTED.index(self.name)
            if idx + 1 < len(SUGGESTED):
                self.name_idx = idx + 1
                self.name = SUGGESTED[self.name_idx]

    def _next_suggested(self, delta: int):
        self.name_idx = (self.name_idx + delta) % len(SUGGESTED)
        self.name = SUGGESTED[self.name_idx]
        self.message = ""

    def _draw(self) -> np.ndarray:
        img_w = self.disp.shape[1]
        canvas = np.zeros((self.disp.shape[0], img_w + 260, 3), dtype=np.uint8)
        canvas[:, :img_w] = self.disp

        if self.start and self.end:
            cv2.rectangle(canvas, self.start, self.end, (0, 255, 100), 2)

        panel = canvas[:, img_w:]
        panel[:] = (20, 20, 20)

        cv2.putText(panel, "Template atual:", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        cv2.putText(panel, self.name, (8, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 150), 2)

        cv2.line(panel, (0, 58), (259, 58), (50, 50, 50), 1)
        cv2.putText(panel, "Sugeridos:", (8, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 100), 1)
        for i, s in enumerate(SUGGESTED):
            saved  = (TEMPLATES_DIR / f"{s}.png").exists()
            color  = (80, 200, 80) if saved else (160, 160, 160)
            active = (255, 255, 255) if s == self.name else color
            prefix = "✓ " if saved else "  "
            cv2.putText(panel, f"{prefix}{s}", (8, 98 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, active, 1)

        extras = [p.stem for p in TEMPLATES_DIR.glob("*.png")
                  if p.stem not in SUGGESTED and "_v" not in p.stem]
        if extras:
            y = 98 + len(SUGGESTED) * 20 + 10
            cv2.line(panel, (0, y - 6), (259, y - 6), (40, 40, 40), 1)
            for e in extras:
                cv2.putText(panel, f"✓ {e}", (8, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 160, 60), 1)
                y += 18

        if self.message:
            cv2.putText(panel, self.message, (8, panel.shape[0] - 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 220), 1)

        for i, line in enumerate([
            "S = salvar selecao",
            "Tab / setas = proximo/anterior",
            "D = digitar nome livre",
            "Q = sair",
        ]):
            cv2.putText(panel, line, (8, panel.shape[0] - 28 + i * 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (70, 70, 70), 1)

        return canvas

    def run(self):
        while True:
            cv2.imshow(self.WIN, self._draw())
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                self._save()
            elif key == 9:       # Tab
                self._next_suggested(+1)
            elif key == 82:      # seta cima
                self._next_suggested(-1)
            elif key == 84:      # seta baixo
                self._next_suggested(+1)
            elif key == ord('d'):
                print(f"Nome do template [{self.name}]: ", end="", flush=True)
                nome = input().strip()
                if nome:
                    self.name = nome
                    self.message = f"Nome: {nome}"

        cv2.destroyAllWindows()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        print("Uso: python tools/capture_templates.py <frame.png ou video.mp4>")
        sys.exit(1)
    TemplateCapturer(path).run()


if __name__ == "__main__":
    main()
