"""
Regressão do card_reader SEM vídeo: compõe boards sintéticos colando os
52 templates reais sobre um feltro artificial, nas posições e espaçamentos
medidos no cliente (slots a ~60px entre centros, cartas em y≈224 da mesa).

Protege contra regressões nas três frentes que já quebraram em produção:
  - rank por glifo (dígitos parecidos com blur: 5↔3, 3↔6, 7↔2, T de dois
    componentes)
  - ruído de borda de carta vizinha no recorte do glifo
  - escala de renderização diferente do template
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from vision.card_reader import (
    read_board, find_board_scale, read_board_detailed, _get_bank, _fmt,
)

FELT  = (60, 80, 70)        # BGR aproximado do feltro do cliente
MESA_W, MESA_H = 960, 540
# Topo das cartas: no cliente real é y≈224 com cartas de 76px. Os templates
# herdados têm recortes heterogêneos (até 97px de altura, com margem de
# feltro), então o paste sintético usa y=200 para o MAIOR template ainda
# caber inteiro dentro do ROI do board (y < 300) — senão o matching nunca
# alcança a posição exata e a carta some.
CARD_Y  = 200
SLOT_X0 = 336               # x do primeiro slot (medido)
SLOT_DX = 60                # distância entre centros (medido: 58-62px)


def _mesa_with_board(cards: list[str], *, gap_dx: int = SLOT_DX,
                     scale: float = 1.0, blur_sigma: float = 0.0) -> np.ndarray:
    bank = _get_bank()
    mesa = np.full((MESA_H, MESA_W, 3), FELT, dtype=np.uint8)
    x = SLOT_X0
    for card in cards:
        tmpl = bank[card.lower()]
        if scale != 1.0:
            tmpl = cv2.resize(tmpl, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        h, w = tmpl.shape[:2]
        mesa[CARD_Y:CARD_Y + h, x:x + w] = tmpl
        x += gap_dx if gap_dx >= w else w   # gap_dx < largura ⇒ encostadas
    if blur_sigma > 0:
        mesa = cv2.GaussianBlur(mesa, (0, 0), blur_sigma)
    return mesa


def _boards_of_all_52() -> list[list[str]]:
    cards = sorted(_get_bank().keys())
    assert len(cards) == 52
    boards = [cards[i:i + 5] for i in range(0, 50, 5)]
    boards.append(cards[47:52])      # cobre as 2 últimas
    return boards


@pytest.mark.parametrize("board", _boards_of_all_52(),
                         ids=lambda b: "-".join(b))
def test_todas_as_52_cartas(board):
    mesa = _mesa_with_board(board)
    got = read_board(mesa)
    assert got == [_fmt(c) for c in board]


@pytest.mark.parametrize("sigma", [0.6, 1.0])
def test_blur_de_compressao(sigma):
    # cartas que já confundiram em produção: 5↔3, 3↔6, 7↔2, T
    board = ["5s", "3d", "7s", "tc", "6c"]
    mesa = _mesa_with_board(board, blur_sigma=sigma)
    got = read_board(mesa)
    assert got == [_fmt(c) for c in board], f"blur sigma={sigma}"


def test_cartas_encostadas_ruido_de_borda():
    board = ["3d", "8c", "6s"]
    mesa = _mesa_with_board(board, gap_dx=0)   # sem vão entre cartas
    got = read_board(mesa)
    assert got == [_fmt(c) for c in board]


def test_escala_menor_com_deteccao():
    board = ["jd", "5s", "2h"]
    mesa = _mesa_with_board(board, scale=0.92)
    scale = find_board_scale(mesa)
    assert scale is not None and scale != 1.0, "não detectou escala ≠ 1.0"
    got = [c for c, _ in read_board_detailed(mesa, scale)]
    assert got == [_fmt(c) for c in board]


def test_mesa_vazia_sem_falsos_positivos():
    mesa = np.full((MESA_H, MESA_W, 3), FELT, dtype=np.uint8)
    assert read_board(mesa) == []
