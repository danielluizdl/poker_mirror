"""
Self-test do scorer + gabarito_parser SEM depender de vídeo.

Por que existe: neste ambiente (container remoto) não há `video.mp4` nem um
gabarito real, então `test_pipeline_slice.py` não pode rodar. Este teste
exercita a maquinaria de pontuação de ponta a ponta usando como gabarito as
12 mãos já geradas e commitadas em `output/hand_history_slice.txt`:

  1. parseia o HH commitado como gabarito (parse_gabarito_file);
  2. reconstrói objetos Hand "perfeitos" a partir desse mesmo gabarito;
  3. pontua Hand×gabarito — campos extraídos devem dar 1.00;
  4. corrompe uma mão de propósito e confirma que o scorer detecta a queda.

Quando você tiver o vídeo e um gabarito real localmente, o fluxo é:
  hands  = [trackers...]            # do pipeline real
  gab    = parse_gabarito_file("tests/gabarito.txt")
  report = score_all(hands, gab)
  print(report.summary())

  python tools/test_scorer.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from engine.hand_tracker import Hand
from engine.gabarito_parser import GabaritoHand, parse_gabarito_file
from engine.scorer import score_all, score_hand


SLICE = Path(__file__).parent.parent / "output" / "hand_history_slice.txt"


def gab_to_hand(g: GabaritoHand) -> Hand:
    """Reconstrói uma Hand de visão 'perfeita' a partir de uma mão de gabarito."""
    pot_str = None
    if g.total_pot:
        val, unit = g.total_pot
        pot_str = f"{val:g} {unit}".replace(" $", "").strip()
        if unit == "$":
            pot_str = f"${val:g}"
    # uma street → o mesmo valor de pote (só precisamos das chaves p/ a sequência)
    pot_by_street = {s: (pot_str or "0 BB") for s in g.streets}
    return Hand(
        table_name="", stakes={}, game="NLHE", players=[], dealer_pos=(0, 0),
        blinds={}, hero_nick=g.hero_nick or "Hero",
        hero_cards=list(g.hole_cards), board=list(g.board_cards),
        pot_by_street=pot_by_street, frame_start=0, frame_end=0,
    )


def main() -> int:
    gabarito = parse_gabarito_file(SLICE)
    print(f"Gabarito: {len(gabarito)} mãos parseadas de {SLICE.name}\n")
    if not gabarito:
        print("FALHOU: parser não extraiu nenhuma mão.")
        return 1

    hands = [gab_to_hand(g) for g in gabarito]

    # 1) Auto-consistência: mãos idênticas ao gabarito devem pontuar 1.00 nos
    #    campos que a visão extrai (board, hole, streets, pot).
    report = score_all(hands, gabarito)
    print(report.summary())
    print()

    ok = True
    for s in report.scores:
        for fld in ("board", "hole", "streets", "pot"):
            v = s.fields.get(fld)
            if v is not None and v < 0.999:
                print(f"  ! {s.hand_id}: {fld}={v:.2f} esperado 1.00 — {s.details.get(fld)}")
                ok = False
    print("Auto-consistência:", "OK ✅" if ok else "DIVERGÊNCIAS ⚠️")

    # 2) Detecção de erro: corrompe o board da 1ª mão e exige queda no score.
    bad = gab_to_hand(gabarito[0])
    if bad.board:
        bad.board = bad.board[:]
        bad.board[0] = "2c" if bad.board[0] != "2c" else "3d"
    s_bad = score_hand(bad, gabarito[0])
    detected = (s_bad.fields.get("board") or 0) < (report.scores[0].fields.get("board") or 1)
    print("Detecção de erro injetado:",
          f"board {report.scores[0].fields.get('board'):.2f} → {s_bad.fields.get('board'):.2f}",
          "OK ✅" if detected else "NÃO DETECTOU ⚠️")

    return 0 if (ok and detected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
