"""
Poker Mirror — rastreador de mãos via template matching.

Uso:
  python main.py video.mp4              # processa vídeo
  python main.py --scan frame.png       # testa detecção num frame
  python tools/capture_templates.py video.mp4   # captura templates visuais
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == "--scan":
        _scan(sys.argv[2])
    else:
        _process(sys.argv[1])


def _scan(image_path: str):
    """Mostra quais templates foram encontrados num frame, mesa por mesa."""
    import cv2
    from vision.template_finder import TemplateFinder
    from capture.table_regions import TABLES

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Não encontrou: {image_path}")
        sys.exit(1)

    finder = TemplateFinder()
    available = finder.available()
    if not available:
        print("Nenhum template salvo. Rode: python tools/capture_templates.py <frame>")
        sys.exit(1)

    print(f"\nFrame: {image_path}  ({frame.shape[1]}x{frame.shape[0]})")
    print(f"Templates: {available}\n")

    COLORS = {
        "pot_label":  (0,   255, 100),
        "dealer_btn": (0,   180, 255),
        "sb_label":   (255, 200,   0),
        "bb_label":   (255, 100,   0),
        "str_label":  (180,   0, 255),
    }

    vis = frame.copy()
    total_found = 0

    for table in TABLES:
        crop = table.crop(frame)
        print(f"── {table.name} ──")
        for name in available:
            color   = COLORS.get(name, (200, 200, 200))
            matches = finder.find_all(crop, name)
            if matches:
                total_found += len(matches)
                for x, y, w, h in matches:
                    gx, gy = table.to_global(x, y)
                    cv2.rectangle(vis, (gx, gy), (gx + w, gy + h), color, 2)
                    cv2.putText(vis, name, (gx, gy - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                print(f"  ✓ {name}: {len(matches)}x em {[(x,y) for x,y,_,_ in matches]}")
            else:
                print(f"  ✗ {name}: não encontrado")
        print()

    print(f"Total: {total_found} detecções em {len(TABLES)} mesas\n")

    # Desenha separadores das mesas
    h, w = frame.shape[:2]
    cv2.line(vis, (w//2, 0), (w//2, h), (60, 60, 60), 1)
    cv2.line(vis, (0, h//2), (w, h//2), (60, 60, 60), 1)
    for table in TABLES:
        cv2.putText(vis, table.name, (table.x + 6, table.y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

    cv2.imshow("Poker Mirror — Scan", cv2.resize(vis, None, fx=0.7, fy=0.7))
    print("Pressione qualquer tecla para fechar.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _process(video_path: str):
    """Pipeline completo: vídeo → hand histories."""
    from datetime import datetime, timedelta
    from rapidocr_onnxruntime import RapidOCR
    from vision.template_finder import TemplateFinder
    from capture.video_reader import VideoReader
    from capture.table_regions import TABLES
    from engine.hand_tracker import TableTracker
    from output.hh_writer import HandHistoryWriter

    print(f"\nPoker Mirror — processando: {video_path}")

    reader  = VideoReader(video_path)
    finder  = TemplateFinder()
    ocr     = RapidOCR()
    writer  = HandHistoryWriter("output/hand_history.txt")

    print(f"Vídeo: {reader.total_frames} frames  {reader.duration_s:.0f}s  {reader.fps:.0f}fps")
    print(f"Templates: {finder.available()}\n")

    # Um tracker por mesa
    trackers   = {t.index: TableTracker(t, finder, ocr) for t in TABLES}
    table_info = {}   # lido uma vez no primeiro frame

    hands_total = 0
    frames_proc = 0

    for vf in reader.frames():
        frames_proc += 1

        # Lê info do título uma vez por mesa (estável durante toda a sessão)
        if not table_info:
            for t in TABLES:
                mesa = t.crop(vf.image)
                table_info[t.index] = t.read_title(vf.image, ocr)

        for t in TABLES:
            mesa = t.crop(vf.image)
            hand = trackers[t.index].process(mesa, vf.index, table_info[t.index])
            if hand:
                ts = datetime.now() + timedelta(seconds=vf.timestamp)
                n  = writer.write(hand, ts)
                hands_total += 1
                print(f"  Mão #{n:03d}  {hand.table_name:<12s}  "
                      f"streets={list(hand.pot_by_street.keys())}  "
                      f"jogadores={len(hand.players)}  "
                      f"hero={hand.hero_nick}")

        if frames_proc % 500 == 0:
            pct = vf.index / reader.total_frames * 100
            print(f"  [{pct:5.1f}%]  frames processados: {frames_proc}  mãos: {hands_total}")

    # Finaliza mãos ainda abertas no último frame
    for t in TABLES:
        tracker = trackers[t.index]
        if tracker._phase.value not in ("idle", "complete"):
            hand = tracker._finish_hand(reader.total_frames)
            if hand.players:
                n = writer.write(hand)
                hands_total += 1

    print(f"\nConcluído: {hands_total} mãos detectadas → {writer.path}")


if __name__ == "__main__":
    main()
