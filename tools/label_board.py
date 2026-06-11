"""
Ferramenta de rotulagem para ground truth de cartas no board.

Uso:
  python tools/label_board.py video.mp4

Controles:
  ← →     : frame anterior / próximo
  0        : sem cartas no board
  3        : flop (3 cartas)
  4        : turn (4 cartas)
  5        : river (5 cartas)
  S        : pula este frame sem rotular
  Q / ESC  : salva e sai

Salva: tools/board_labels.json
"""
import sys
import json
import cv2
import numpy as np
from pathlib import Path

LABELS_FILE = Path(__file__).parent / "board_labels.json"
STEP_PCT    = 0.005   # avança 0,5% do vídeo por vez (~8s num vídeo de 10min)

TABLE_POSITIONS = [
    (0,   0,   "top_left"),
    (960, 0,   "top_right"),
    (0,   540, "bottom_left"),
    (960, 540, "bottom_right"),
]

BOARD_ROI = (185, 265, 220, 680)   # y1, y2, x1, x2 dentro de cada mesa 960x540

KEY_MAP = {
    ord('0'): 0,
    ord('3'): 3,
    ord('4'): 4,
    ord('5'): 5,
}


def load_labels() -> dict:
    if LABELS_FILE.exists():
        return json.loads(LABELS_FILE.read_text())
    return {}


def save_labels(labels: dict):
    LABELS_FILE.write_text(json.dumps(labels, indent=2))
    print(f"\nSalvo: {LABELS_FILE}  ({len(labels)} rótulos)")


def draw_overlay(frame: np.ndarray, frame_idx: int, total: int,
                 mesa_idx: int, labels: dict) -> np.ndarray:
    vis = frame.copy()
    pct = frame_idx / total * 100

    # Desenha separadores e realça a mesa selecionada
    h, w = vis.shape[:2]
    cv2.line(vis, (w//2, 0), (w//2, h), (60, 60, 60), 2)
    cv2.line(vis, (0, h//2), (w, h//2), (60, 60, 60), 2)

    for i, (tx, ty, name) in enumerate(TABLE_POSITIONS):
        color = (0, 255, 0) if i == mesa_idx else (40, 40, 40)
        thick = 3 if i == mesa_idx else 1
        cv2.rectangle(vis, (tx+1, ty+1), (tx+959, ty+539), color, thick)

        # Mostra rótulo existente
        key = f"{frame_idx}_{i}"
        if key in labels:
            n = labels[key]
            txt = f"{n} cartas" if n > 0 else "sem cartas"
            cv2.putText(vis, txt, (tx+10, ty+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Destaca o board ROI da mesa selecionada
        if i == mesa_idx:
            y1, y2, x1, x2 = BOARD_ROI
            cv2.rectangle(vis,
                          (tx + x1, ty + y1),
                          (tx + x2, ty + y2),
                          (0, 200, 255), 2)

    # HUD
    cv2.putText(vis, f"Frame {frame_idx}/{total}  ({pct:.1f}%)",
                (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Mesa: {TABLE_POSITIONS[mesa_idx][2]}  (Tab=proxima)",
                (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(vis, "0=sem  3=flop  4=turn  5=river  S=pula  Q=sair",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return vis


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    video_path = sys.argv[1]
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step  = max(1, int(total * STEP_PCT))

    labels    = load_labels()
    frame_idx = 0
    mesa_idx  = 0
    frame     = None

    print(f"Vídeo: {total} frames")
    print(f"Rótulos existentes: {len(labels)}")
    print("Controles: ←/→ navega  Tab=proxima mesa  0/3/4/5=rotula  S=pula  Q=sair\n")

    cv2.namedWindow("Board Labeler", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Board Labeler", 1280, 720)

    def load_frame(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        return f if ok else frame

    frame = load_frame(frame_idx)

    while True:
        if frame is not None:
            vis = draw_overlay(frame, frame_idx, total, mesa_idx, labels)
            cv2.imshow("Board Labeler", vis)

        key = cv2.waitKey(50) & 0xFF

        if key in (ord('q'), ord('Q'), 27):   # Q ou ESC
            break

        elif key == 83 or key == 3:            # → ou D
            frame_idx = min(frame_idx + step, total - 1)
            frame = load_frame(frame_idx)

        elif key == 81 or key == 2:            # ← ou A
            frame_idx = max(frame_idx - step, 0)
            frame = load_frame(frame_idx)

        elif key == 9:                          # Tab = próxima mesa
            mesa_idx = (mesa_idx + 1) % 4

        elif key in KEY_MAP:
            n = KEY_MAP[key]
            lbl_key = f"{frame_idx}_{mesa_idx}"
            labels[lbl_key] = n
            mesa_name = TABLE_POSITIONS[mesa_idx][2]
            print(f"  Rotulado: frame {frame_idx} ({frame_idx/total*100:.1f}%)  "
                  f"mesa {mesa_name}: {n} cartas")
            # Avança automaticamente para próxima mesa
            mesa_idx = (mesa_idx + 1) % 4

        elif key in (ord('s'), ord('S')):       # pula sem rotular
            frame_idx = min(frame_idx + step, total - 1)
            frame = load_frame(frame_idx)

    cap.release()
    cv2.destroyAllWindows()
    save_labels(labels)


if __name__ == "__main__":
    main()
