"""
Validação contra ground truth real: roda o pipeline num vídeo e pontua
as mãos extraídas contra um gabarito verificado à mão.

  python tools/validate_gabarito.py <video> <gabarito.txt> [max_seconds]

Uso típico (vídeo de 1 min do Capturer_Hand, 3 mãos verificadas):

  python tools/validate_gabarito.py ../Capturer_Hand/video_cortado_1min.mp4 \
      ../Capturer_Hand/gabarito.txt
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rapidocr_onnxruntime import RapidOCR

from vision.template_finder import TemplateFinder
from capture.video_reader import VideoReader
from capture.table_regions import TABLES
from engine.hand_tracker import TableTracker
from engine.gabarito_parser import parse_gabarito_file
from engine.scorer import score_all


def run_pipeline(video_path: str, max_seconds: float):
    reader = VideoReader(video_path)
    finder = TemplateFinder()
    ocr    = RapidOCR()

    trackers   = {t.index: TableTracker(t, finder, ocr) for t in TABLES}
    table_info = {}
    hands = []
    frames_proc = 0
    t0 = time.time()

    for vf in reader.frames():
        if max_seconds and vf.timestamp > max_seconds:
            break
        frames_proc += 1

        if not table_info:
            for t in TABLES:
                table_info[t.index] = t.read_title(vf.image, ocr)

        for t in TABLES:
            mesa = t.crop(vf.image)
            hand = trackers[t.index].process(mesa, vf.index, table_info[t.index])
            if hand:
                hands.append(hand)

    # Mãos ainda abertas no fim do vídeo
    for t in TABLES:
        tr = trackers[t.index]
        if tr._phase.value not in ("idle", "complete"):
            hand = tr._finish_hand(0)
            if hand.players:
                hands.append(hand)

    dt = time.time() - t0
    print(f"{frames_proc} frames processados em {dt:.0f}s — {len(hands)} mãos extraídas")
    return hands


def main(video: str, gabarito_path: str, max_seconds: float):
    gabarito = parse_gabarito_file(gabarito_path)
    print(f"Gabarito: {len(gabarito)} mãos verificadas "
          f"({', '.join(g.table_name for g in gabarito)})\n")

    hands = run_pipeline(video, max_seconds)
    for h in hands:
        print(f"  visão: {h.table_name:<10s} hero={h.hero_cards} "
              f"board={h.board} streets={h.street_sequence()} "
              f"ações={h.actions_by_street}")
    print()

    report = score_all(hands, gabarito)
    print(report.summary())
    print()
    for s in report.scores:
        print(f"--- {s.hand_id} ---")
        for k, v in s.details.items():
            mark = ""
            if s.fields.get(k) is not None and s.fields[k] < 1.0:
                mark = "  ◄ ERRO" if s.fields[k] < 1.0 else ""
            print(f"  {k:<8s} {v}{mark}")


if __name__ == "__main__":
    video    = sys.argv[1]
    gabarito = sys.argv[2]
    secs     = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    main(video, gabarito, secs)
