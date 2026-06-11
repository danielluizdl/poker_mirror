"""
Teste empírico: os templates de cartas (Capturer_Hand) batem neste vídeo?

Roda os 52 templates sobre a faixa do board de cada mesa de um frame
e imprime os melhores scores. Uso:

  python tools/test_card_match.py frame_with_cards.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from capture.table_regions import TABLES

CARDS_DIR = Path(__file__).parent.parent / "templates" / "cards"

# Faixa generosa do board (mais alta que o template de 86px)
BOARD_Y1, BOARD_Y2 = 140, 300
BOARD_X1, BOARD_X2 = 180, 760


def load_templates() -> dict[str, np.ndarray]:
    bank = {}
    for p in sorted(CARDS_DIR.glob("*.png")):
        img = cv2.imread(str(p))
        if img is not None:
            bank[p.stem] = img
    return bank


def main(frame_path: str):
    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"Não encontrou: {frame_path}")
        sys.exit(1)

    bank = load_templates()
    print(f"{len(bank)} templates  |  frame {frame.shape[1]}x{frame.shape[0]}\n")

    for table in TABLES:
        mesa = table.crop(frame)
        strip = mesa[BOARD_Y1:BOARD_Y2, BOARD_X1:BOARD_X2]

        hits = []
        for card, tmpl in bank.items():
            th, tw = tmpl.shape[:2]
            if th > strip.shape[0] or tw > strip.shape[1]:
                continue
            res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            hits.append((score, card, loc[0] + BOARD_X1, loc[1] + BOARD_Y1))

        hits.sort(reverse=True)
        top = ", ".join(f"{c}={s:.2f}@({x},{y})" for s, c, x, y in hits[:8])
        print(f"{table.name:<14s} {top}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "frame_with_cards.png")
