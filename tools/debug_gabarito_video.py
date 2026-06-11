"""
Diagnóstico dos erros da validação contra o video_cortado_1min.mp4:
  - mesa 1 (HL4017): board esperado Jd 5s 2h / +3d / +7s — saiu quase todo errado
  - mesa 3 (HL3048): hero esperado 2c 6s — não foi lido

Varre o vídeo a 2fps e imprime o que os readers devolvem por frame.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
from rapidocr_onnxruntime import RapidOCR

from capture.table_regions import TABLES
from vision.card_reader import read_board_detailed, read_hero_cards

video = sys.argv[1] if len(sys.argv) > 1 else "../Capturer_Hand/video_cortado_1min.mp4"

ocr = RapidOCR()
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
step = int(fps / 2)  # 2 fps

n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if n % step != 0:
        n += 1
        continue
    t = n / fps
    mesa1 = TABLES[1].crop(frame)
    mesa3 = TABLES[3].crop(frame)
    board1 = read_board_detailed(mesa1)
    hero3 = read_hero_cards(mesa3, ocr)
    if board1 or hero3:
        print(f"t={t:5.1f}s  mesa1.board={[(c, x) for c, x in board1]}  "
              f"mesa3.hero={hero3}")
    n += 1
