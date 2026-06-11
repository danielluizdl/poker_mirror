"""
Diagnóstico completo de um frame: mostra tudo que já conseguimos captar.

Uso:
  python tools/diagnose.py frame_with_cards.png
  python tools/diagnose.py video.mp4 30        # frame no pct 30% do video
"""
import sys, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapidocr_onnxruntime import RapidOCR
from vision.template_finder import TemplateFinder
from capture.table_regions import TABLES
from vision.ocr_reader import read_pot, read_blinds, read_players

# ── cores por template ─────────────────────────────────────────────────────
COLORS = {
    "pot_label":  (0,   255, 100),
    "dealer_btn": (0,   180, 255),
    "sb_label":   (255, 200,   0),
    "bb_label":   (255, 100,   0),
    "str_label":  (180,   0, 255),
}


def load_frame(path: str, pct: int = 10) -> np.ndarray:  # noqa: keep for import compat
    if path.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
        cap   = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * pct / 100))
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None
    return cv2.imread(path)



def diagnose(frame: np.ndarray):
    ocr    = RapidOCR()
    finder = TemplateFinder()
    vis    = frame.copy()

    # Separadores de mesa
    h, w = frame.shape[:2]
    cv2.line(vis, (w//2, 0), (w//2, h), (50, 50, 50), 1)
    cv2.line(vis, (0, h//2), (w, h//2), (50, 50, 50), 1)

    for table in TABLES:
        mesa = table.crop(frame)
        print(f"\n{'='*52}")
        print(f"  MESA: {table.name}")

        # ── Título ────────────────────────────────────────────
        info = table.read_title(frame, ocr)
        print(f"  Tabela : {info['table_name']}")
        print(f"  Stakes : SB={info['sb']} / BB={info['bb']} / "
              f"STR={info['str']} / Ante={info['ante']}  [{info['game']}]")

        # ── Templates ─────────────────────────────────────────
        found_tpls = []
        for name in finder.available():
            color   = COLORS.get(name, (200, 200, 200))
            matches = finder.find_all(mesa, name)
            if matches:
                found_tpls.append(name)
                for x, y, bw, bh in matches:
                    gx, gy = table.to_global(x, y)
                    cv2.rectangle(vis, (gx, gy), (gx+bw, gy+bh), color, 2)
                    cv2.putText(vis, name, (gx, gy - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        print(f"  Templates detectados: {found_tpls if found_tpls else 'nenhum'}")

        # ── OCR ───────────────────────────────────────────────

        # Pote (à direita do pot_label)
        pot_val = read_pot(mesa, finder, ocr)
        print(f"  Pote   : {pot_val if pot_val else '?'}")

        # Blinds (CCW a partir do dealer btn)
        blinds = read_blinds(mesa, finder, ocr)
        for role in ("sb", "bb", "str"):
            b = blinds.get(role)
            if b:
                x, y, bw, bh = b["pos"]
                gx, gy = table.to_global(x, y)
                cv2.rectangle(vis, (gx, gy), (gx+bw, gy+bh), COLORS[f"{role}_label"], 2)
                print(f"  {role.upper():<4s}: {b['value_text']}")
            else:
                print(f"  {role.upper():<4s}: não encontrado")

        # Jogadores
        players = read_players(mesa, ocr)
        print(f"  Jogadores ({len(players)}):")
        for p in players:
            print(f"    {p['nick']:<20s}  {p['stack']}")
            gx, gy = table.to_global(int(p["cx"]), int(p["cy"]))
            cv2.putText(vis, p["nick"], (gx - 30, gy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 100), 1)
            cv2.putText(vis, p["stack"], (gx - 30, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 220, 220), 1)

        # Label da mesa no visual
        cv2.putText(vis, f"{info['table_name']}  {info['sb']}/{info['bb']}/{info['str']}",
                    (table.x + 6, table.y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    print(f"\n{'='*52}\n")
    return vis


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    path = sys.argv[1]
    pct  = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    frame = load_frame(path, pct)
    if frame is None:
        print(f"Erro ao carregar: {path}")
        sys.exit(1)

    print(f"Frame: {path}" + (f"  ({pct}%)" if path.endswith((".mp4",".avi",".mkv")) else ""))
    vis = diagnose(frame)

    out = "frames_sample/diagnose_output.png"
    cv2.imwrite(out, vis)
    print(f"Imagem salva: {out}")

    cv2.imshow("Poker Mirror — Diagnose", cv2.resize(vis, None, fx=0.7, fy=0.7))
    print("Pressione qualquer tecla para fechar.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
