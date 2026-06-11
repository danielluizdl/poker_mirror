"""
Round-trip: Hand → hh_writer → gabarito_parser → scorer = 1.00.

Garante que o que a visão extrai chega ÍNTEGRO no hand history final:
constrói Hands sintéticas com os dados das 3 mãos reais do gabarito,
escreve no formato PokerStars, re-parseia e pontua contra o gabarito
original. Qualquer perda de informação no writer (ou regressão no parser)
derruba o score.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.gabarito_parser import parse_gabarito_file, GabaritoHand
from engine.hand_tracker import Hand
from engine.scorer import score_hand
from output.hh_writer import format_hand

GABARITO = Path(__file__).parent / "gabarito_real.txt"
STAKES   = {"sb": 0.05, "bb": 0.10, "str": 0.20, "ante": 0.05}


def _hand_from_gabarito(gab: GabaritoHand) -> Hand:
    """Hand como a visão produziria, com os dados verificados do gabarito."""
    pot_by_street = {"posting": None, "preflop": None}
    for s in gab.streets:
        pot_by_street.setdefault(s, None)
    if gab.total_pot:
        val, unit = gab.total_pot
        bb_val = val / STAKES["bb"] if unit == "$" else val
        last = [s for s in ("river", "turn", "flop", "preflop") if s in pot_by_street][0]
        pot_by_street[last] = f"{bb_val:g} BB".replace(".", ",")

    players = [{"nick": f"player{i}", "stack": "100 BB", "cx": 100 * i, "cy": 50}
               for i in range(1, 9)]
    players[0]["nick"] = gab.hero_nick or "Hero"

    return Hand(
        table_name    = gab.table_name,
        stakes        = dict(STAKES),
        game          = "NLHE",
        players       = players,
        dealer_pos    = (100, 50),
        blinds        = {},
        hero_nick     = gab.hero_nick or "Hero",
        hero_cards    = list(gab.hole_cards),
        board         = list(gab.board_cards),
        pot_by_street = pot_by_street,
        frame_start   = 0,
        frame_end     = 100,
    )


@pytest.fixture(scope="module")
def gabarito():
    hands = parse_gabarito_file(GABARITO)
    assert len(hands) == 3
    return hands


def test_roundtrip_score_perfeito(gabarito):
    from engine.gabarito_parser import parse_gabarito
    for gab in gabarito:
        hand = _hand_from_gabarito(gab)
        texto = format_hand(hand, hand_num=1)
        reparsed = parse_gabarito(texto)
        assert len(reparsed) == 1, f"writer gerou texto não-parseável:\n{texto}"

        # Hand re-construída do texto re-parseado, pontuada contra o ORIGINAL
        hand2 = _hand_from_gabarito(reparsed[0])
        hand2.table_name = reparsed[0].table_name
        score = score_hand(hand2, gab)
        for campo in ("board", "hole", "streets", "pot"):
            assert score.fields[campo] == pytest.approx(1.0), (
                f"{gab.hand_id}/{campo}: {score.fields[campo]} — "
                f"{score.details[campo]}\n--- HH gerado ---\n{texto}"
            )


def test_formato_essencial(gabarito):
    """Linhas obrigatórias do formato PokerStars presentes e bem formadas."""
    hand = _hand_from_gabarito(gabarito[0])
    texto = format_hand(hand, hand_num=42)
    assert "PokerStars Hand #42: Hold'em No Limit ($0.05/$0.10/$0.20(0.05))" in texto
    assert "is the button" in texto
    assert "posts the ante $0.05" in texto
    assert "*** HOLE CARDS ***" in texto
    assert "*** SUMMARY ***" in texto
    assert "| Rake $0.00" in texto
    assert "Board [" in texto


def test_mao_sem_board_nao_emite_streets(gabarito):
    gab = gabarito[0]
    hand = _hand_from_gabarito(gab)
    hand.board = []
    hand.pot_by_street = {"posting": None, "preflop": "7,5 BB"}
    texto = format_hand(hand, hand_num=1)
    assert "*** FLOP ***" not in texto
    assert "Board [" not in texto
    assert "Total pot $0.75" in texto
