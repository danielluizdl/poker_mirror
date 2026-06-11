"""
Teste de ponta a ponta num trecho do vídeo (primeiros N segundos).

  python tools/test_pipeline_slice.py video.mp4 150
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
from output.hh_writer import HandHistoryWriter


def main(video_path: str, max_seconds: float):
    reader = VideoReader(video_path)
    finder = TemplateFinder()
    ocr    = RapidOCR()
    writer = HandHistoryWriter("output/hand_history_slice.txt")

    trackers   = {t.index: TableTracker(t, finder, ocr) for t in TABLES}
    table_info = {}
    hands = frames_proc = 0
    t0 = time.time()

    for vf in reader.frames():
        if vf.timestamp > max_seconds:
            break
        frames_proc += 1

        if not table_info:
            for t in TABLES:
                table_info[t.index] = t.read_title(vf.image, ocr)

        for t in TABLES:
            mesa = t.crop(vf.image)
            hand = trackers[t.index].process(mesa, vf.index, table_info[t.index])
            if hand:
                n = writer.write(hand)
                hands += 1
                print(f"Mão #{n}  {hand.table_name:<10s} hero={hand.hero_cards} "
                      f"board={hand.board} streets={hand.street_sequence()}")

    # Mãos ainda abertas
    for t in TABLES:
        tr = trackers[t.index]
        if tr._phase.value not in ("idle", "complete"):
            hand = tr._finish_hand(0)
            if hand.players:
                n = writer.write(hand)
                hands += 1
                print(f"Mão #{n}* {hand.table_name:<10s} hero={hand.hero_cards} "
                      f"board={hand.board} streets={hand.street_sequence()} (aberta)")

    dt = time.time() - t0
    print(f"\n{frames_proc} frames processados em {dt:.0f}s "
          f"({max_seconds:.0f}s de vídeo → {max_seconds/dt:.1f}x tempo real)")
    print(f"{hands} mãos → {writer.path}")


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    secs  = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    main(video, secs)
