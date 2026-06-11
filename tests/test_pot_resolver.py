"""
Testes do pot_resolver contra as sequências REAIS de leituras capturadas
do video_cortado_1min.mp4 (tests/fixtures/pot_reads.json), com os totais
verificados à mão no gabarito.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.pot_resolver import resolve_total_pot

FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "pot_reads.json")
    .read_text(encoding="utf-8")
)


def _parse_bb(txt: str) -> float:
    return float(re.search(r"[\d,.]+", txt).group(0).replace(",", "."))


def _hand_reads(mesa_key: str, hand_key: str):
    mesa = FIXTURES[mesa_key]
    hand = mesa[hand_key]
    t0, t1 = hand["inicio_s"], hand["fim_s"]
    reads = [(t, _parse_bb(txt)) for t, txt in mesa["reads"] if t0 <= t <= t1]
    return reads, hand["fim_s"], hand["total_real_bb"]


CASES = [
    ("mesa2_HL2332", "hand_2287002"),   # aposta devolvida: display 70,7 → real 47,1
    ("mesa3_HL3048", "hand_117002"),    # aposta devolvida: display 171 → real 114
    ("mesa1_HL4017", "hand_117001"),    # showdown: display 21,5 É o real
]


@pytest.mark.parametrize("mesa_key,hand_key", CASES)
def test_fixtures_reais_heuristica(mesa_key, hand_key):
    reads, fim, esperado = _hand_reads(mesa_key, hand_key)
    got = resolve_total_pot(reads, hand_end=fim)
    assert got == pytest.approx(esperado, rel=0.05), (
        f"{hand_key}: resolveu {got}, gabarito {esperado}"
    )


def test_showdown_explicito_usa_valor_final():
    reads, fim, _ = _hand_reads("mesa3_HL3048", "hand_117002")
    assert resolve_total_pot(reads, showdown=True, hand_end=fim) == 171.0


def test_fold_explicito_desconta_ultimo_salto():
    reads, fim, _ = _hand_reads("mesa3_HL3048", "hand_117002")
    assert resolve_total_pot(reads, showdown=False, hand_end=fim) == 114.0


def test_lixo_de_ocr_abaixo_do_maximo_e_descartado():
    reads, fim, esperado = _hand_reads("mesa2_HL2332", "hand_2287002")
    # injeta o caso real de dígito derrubado: '47,1' lido como '7,1'
    poluido = sorted(reads + [(50.0, 7.1), (55.0, 4.0)])
    got = resolve_total_pot(poluido, hand_end=fim)
    assert got == pytest.approx(esperado, rel=0.05)


def test_sem_leituras():
    assert resolve_total_pot([]) is None


def test_leitura_unica():
    assert resolve_total_pot([(3.0, 9.5)]) == 9.5
