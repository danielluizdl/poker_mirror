"""
Lê as cartas da mesa: board (comunitárias) e hole cards do hero.

Board — template matching com os 52 PNGs em templates/cards/ (origem:
projeto Capturer_Hand, mesmo cliente WPT Global/Nexa). Validado contra
frames reais deste vídeo: cartas presentes pontuam 0.95+, mesas sem
cartas ficam abaixo de 0.40.

Hero — as cartas do hero são renderizadas menores (~70%) e levemente
rotacionadas, então template matching 1:1 não funciona. Usa-se a cor de
fundo da carta (HSV) para o naipe + OCR para o rank.

Cores dos naipes no WPT Global (confirmadas em frames reais):
  ♣ paus    = VERDE   (H 55-90)
  ♦ ouros   = AZUL    (H 95-130)
  ♥ copas   = VERMELHO (H <15 ou >165)
  ♠ espadas = ESCURO  (V < 90) ou dessaturado (S < 50)
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

CARDS_DIR = Path("templates") / "cards"

# Faixa onde o board pode aparecer (relativo à mesa 960x540).
# Generosa de propósito: cobre a variação de y entre mesas top (~221)
# e bottom (~201) observada nos frames reais.
_BOARD_Y1, _BOARD_Y2 = 140, 300
_BOARD_X1, _BOARD_X2 = 180, 760

_MIN_SCORE  = 0.70   # threshold de aceitação em meia resolução
                     # (medido: cartas reais 0.87+, ruído <0.45)
_NMS_RADIUS = 30     # cartas do board ficam ~60px entre centros

# Área onde as hole cards do hero podem aparecer (medida em frames reais).
# A posição exata varia alguns pixels entre mesas, então a localização
# das cartas dentro deste ROI é dinâmica (por máscara de cor).
# y1=350: janelas maiores renderizam as cartas mais acima — com 370 o topo
# dos glifos era cortado no video_cortado_1min (validação com gabarito).
# y2=438 fica acima da barra com o nick do hero (texto branco confunde
# a localização por máscara).
_HERO_Y1, _HERO_Y2 = 350, 438
_HERO_X1, _HERO_X2 = 400, 540

# Fração mínima de pixels branco-vivos (o glifo do rank) no ROI do hero
# para considerar que há cartas. Medido: cartas ≥ 0.06, avatar = 0.00.
_HERO_WHITE_MIN = 0.03

_VALID_RANKS = set("23456789TJQKA")
_RANK_RE = re.compile(r"(10|[2-9TJQKA])")

# Confusões conhecidas da fonte do WPT Global no OCR
_OCR_SUBSTITUTIONS = {"Z": "2", "%": "2", "B": "6", "G": "6", "D": "6", "O": "Q"}


# ── Banco de templates ────────────────────────────────────────────────────────

_bank: dict[str, np.ndarray] | None = None


def _get_bank() -> dict[str, np.ndarray]:
    global _bank
    if _bank is None:
        _bank = {}
        for p in sorted(CARDS_DIR.glob("*.png")):
            img = cv2.imread(str(p))
            if img is not None:
                _bank[p.stem.lower()] = img
    return _bank


# As cartas renderizam em tamanhos diferentes conforme o tamanho da janela
# da mesa (varia entre gravações e entre mesas da mesma gravação — visto na
# validação com gabarito: board da mesa top-right a ~84% dos templates).
# O banco é reescalado sob demanda e cacheado por escala.

_SCALES = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 1.04, 1.08)
_scaled_banks: dict[float, dict[str, np.ndarray]] = {}


def _get_bank_scaled(scale: float) -> dict[str, np.ndarray]:
    if scale == 1.0:
        return _get_bank()
    if scale not in _scaled_banks:
        _scaled_banks[scale] = {
            card: cv2.resize(tmpl, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA)
            for card, tmpl in _get_bank().items()
        }
    return _scaled_banks[scale]


def find_board_scale(mesa: np.ndarray) -> float | None:
    """
    Detecta a escala de renderização das cartas desta mesa varrendo o banco
    em várias escalas. Na escala certa as cartas reais pontuam 0.95+; numa
    escala errada um template de OUTRO rank pode passar de 0.75 (falso
    positivo) mas não chega a 0.90. Retorna a melhor escala ou None se nada
    convincente foi encontrado (ex: board ainda vazio).

    Custo: 52 templates × 8 escalas — chamar só quando o board muda, e
    cachear o resultado por mesa (a janela não muda de tamanho na sessão).
    """
    strip = mesa[_BOARD_Y1:_BOARD_Y2, _BOARD_X1:_BOARD_X2]
    if strip.size == 0:
        return None

    def quality(scale: float) -> float:
        hits = _nms(_match_board(strip, scale))
        if not hits:
            return 0.0
        scores = sorted((v[4] for v in hits.values()), reverse=True)[:3]
        return sum(scores) / len(scores)

    q_base = quality(1.0)
    best_scale, best_q = 1.0, q_base
    for scale in _SCALES:
        if scale == 1.0:
            continue
        q = quality(scale)
        if q > best_q:
            best_scale, best_q = scale, q

    # Só desvia de 1.0 com vantagem clara — vídeo borrado faz escalas
    # vizinhas empatarem por ruído, e 1.0 é o tamanho nativo dos templates.
    if best_scale != 1.0 and best_q < q_base + 0.05:
        best_scale, best_q = 1.0, q_base
    return best_scale if best_q >= 0.75 else None


# ── Banco de glifos de rank ───────────────────────────────────────────────────
# Extraídos dos próprios templates do board (mesma fonte das cartas do hero,
# que são renderizadas menores e inclinadas). A normalização por bounding box
# remove a escala; a varredura de rotação no classificador remove a inclinação.

_GLYPH_W, _GLYPH_H = 24, 32
_glyph_bank: dict[str, list[np.ndarray]] | None = None


def _glyph_mask(img_bgr: np.ndarray, v_min: int = 150) -> np.ndarray:
    """Máscara dos pixels creme/brancos (glifo e pips) de uma carta."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > v_min) & (hsv[:, :, 1] < 90)).astype(np.uint8)


def _largest_component(mask: np.ndarray, min_frac: float = 0.25) -> np.ndarray:
    """
    Remove componentes conexos pequenos da máscara — ruído de borda
    (pedaços da carta vizinha entram no recorte e, incluídos no bounding
    box, deformam o glifo normalizado: um '3' limpo virava '8').
    Mantém todos os componentes com área ≥ min_frac × maior componente:
    o 'T' renderiza como '10' (dois componentes) e o '1' precisa ficar.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    if n <= 2:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.where(areas >= min_frac * areas.max())[0]
    return np.isin(labels, keep).astype(np.uint8)


def _bbox_norm(mask: np.ndarray) -> np.ndarray | None:
    """Recorta o bounding box da máscara e normaliza para _GLYPH_W x _GLYPH_H."""
    ys, xs = np.where(mask)
    if len(ys) < 15:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(crop.astype(np.float32), (_GLYPH_W, _GLYPH_H))


def _get_glyph_bank() -> dict[str, list[np.ndarray]]:
    """{rank: [glifo normalizado por naipe, ...]} a partir dos 52 templates."""
    global _glyph_bank
    if _glyph_bank is None:
        _glyph_bank = {}
        for card, tmpl in _get_bank().items():
            h, w = tmpl.shape[:2]
            region = tmpl[: int(h * 0.45), : int(w * 0.60)]
            norm = _bbox_norm(_glyph_mask(region))
            if norm is not None:
                rank = card[0].upper()
                _glyph_bank.setdefault(rank, []).append(norm)
    return _glyph_bank


def _classify_rank_glyph(mask: np.ndarray, min_score: float = 0.72,
                         angles: tuple = (-9, -6, -3, 0, 3, 6, 9)) -> str | None:
    """
    Classifica o glifo branco de um rank comparando a forma com os glifos
    dos templates do board. `angles` varre rotações (as hole cards do hero
    ficam em leque; cartas do board são retas — usar angles=(0,)).
    """
    if mask is None or mask.size == 0 or mask.sum() < 15:
        return None

    bank = _get_glyph_bank()
    pad = 6
    padded = np.zeros((mask.shape[0] + 2 * pad, mask.shape[1] + 2 * pad),
                      dtype=np.uint8)
    padded[pad:-pad, pad:-pad] = mask
    ph, pw = padded.shape
    center = (pw / 2, ph / 2)

    best_rank, best_score = None, 0.0
    for angle in angles:
        if angle == 0:
            rot = padded
        else:
            rot = cv2.warpAffine(
                padded, cv2.getRotationMatrix2D(center, angle, 1.0), (pw, ph))
        norm = _bbox_norm(rot > 0)
        if norm is None:
            continue
        for rank, refs in bank.items():
            for ref in refs:
                score = 1.0 - float(np.abs(norm - ref).mean())
                if score > best_score:
                    best_rank, best_score = rank, score

    return best_rank if best_score >= min_score else None


def _rank_from_glyph(strip: np.ndarray, x: int, y: int,
                     w: int, h: int) -> str | None:
    """
    Rank de uma carta do board pela forma do glifo branco no canto superior
    esquerdo (mesma região usada para extrair o banco de glifos). Mais
    discriminativo que o matching de carta inteira quando o vídeo é borrado:
    o glifo é pequeno demais para pesar no score global, e dígitos parecidos
    (5↔3, 2↔3, 3↔6, 7↔2) acabam empatando — visto na validação com gabarito.
    """
    ih, iw = strip.shape[:2]
    region = strip[max(0, y):min(ih, y + int(h * 0.45)),
                   max(0, x):min(iw, x + int(w * 0.60))]
    if region.size == 0:
        return None
    mask = _largest_component(_glyph_mask(region))
    return _classify_rank_glyph(mask, angles=(0,))


def _fmt(card: str) -> str:
    """'ah' -> 'Ah', '9c' -> '9c' (formato PokerStars)."""
    return card[0].upper() + card[1]


# ── Naipe pela cor de fundo ───────────────────────────────────────────────────

def detect_suit(region: np.ndarray) -> str | None:
    """
    Naipe pela cor mediana do fundo da carta, ignorando pixels claros
    (o rank e o pip são brancos). Retorna 'c'/'d'/'h'/'s' ou None.
    """
    if region is None or region.size == 0:
        return None

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    bg = hsv[hsv[:, :, 2] < 180]
    if len(bg) < 10:
        return None

    v_med = float(np.median(bg[:, 2]))
    s_med = float(np.median(bg[:, 1]))
    if v_med < 90 or s_med < 50:
        return "s"

    h_med = float(np.median(bg[:, 0]))
    if 55 <= h_med <= 90:
        return "c"
    if 95 <= h_med <= 130:
        return "d"
    if h_med <= 15 or h_med >= 165:
        return "h"
    return None


# ── Board: template matching ──────────────────────────────────────────────────

def read_board(mesa: np.ndarray, scale: float = 1.0) -> list[str]:
    """
    Detecta as cartas comunitárias visíveis. Retorna lista ordenada por
    posição x, ex: ['9c', '9h', 'Tc']. Lista vazia se não há board.
    """
    return [card for card, _ in read_board_detailed(mesa, scale)]


def read_board_detailed(mesa: np.ndarray,
                        scale: float = 1.0) -> list[tuple[str, int]]:
    """
    Como read_board, mas retorna [(carta, x)] — o x permite ao tracker
    votar por slot ao longo de vários frames. `scale` vem de
    find_board_scale (cartas renderizam menores/maiores conforme o
    tamanho da janela da mesa).
    """
    strip = mesa[_BOARD_Y1:_BOARD_Y2, _BOARD_X1:_BOARD_X2]
    if strip.size == 0:
        return []

    hits = _match_board(strip, scale)
    hits = _nms(hits)

    # O matching localiza os slots; rank e naipe são re-classificados por
    # evidência direta do frame (glifo e cor de fundo), mais robustos a blur.
    ih, iw = strip.shape[:2]
    out: list[tuple[str, int]] = []
    for card, (x, y, w, h, _score) in sorted(hits.items(),
                                             key=lambda kv: kv[1][0]):
        region = strip[max(0, y):min(ih, y + h), max(0, x):min(iw, x + w)]
        suit = detect_suit(region) or card[1]
        rank = _rank_from_glyph(strip, x, y, w, h) or card[0].upper()
        out.append((rank + suit, x))
    return out


def _match_board(strip: np.ndarray,
                 scale: float) -> dict[str, tuple[int, int, int, int, float]]:
    """
    Template matching cru do banco (na escala dada) contra o strip.

    Roda em MEIA resolução — 3× mais rápido (CPU modesto, 4 mesas, 52
    templates por frame) e suficiente: o matching só precisa LOCALIZAR os
    slots; rank e naipe são reclassificados em resolução cheia pelo glifo
    e pela cor de fundo. Coordenadas retornadas já em resolução cheia.
    """
    small = cv2.resize(strip, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    half_bank = _get_bank_scaled(scale * 0.5)
    full_bank = _get_bank_scaled(scale)
    hits: dict[str, tuple[int, int, int, int, float]] = {}
    for card, tmpl in half_bank.items():
        th, tw = tmpl.shape[:2]
        if th > small.shape[0] or tw > small.shape[1]:
            continue
        res = cv2.matchTemplate(small, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= _MIN_SCORE:
            fh, fw = full_bank[card].shape[:2]
            hits[card] = (loc[0] * 2, loc[1] * 2, fw, fh, float(score))
    return hits


def _nms(hits: dict, radius: int = _NMS_RADIUS) -> dict:
    """
    Templates de mesmo rank (ex: Td/Ts) pontuam alto no mesmo pixel.
    Mantém só o de maior score por posição espacial.
    """
    items = sorted(hits.items(), key=lambda kv: -kv[1][4])
    kept: dict = {}
    occupied: list[tuple[int, int]] = []

    for card, (x, y, w, h, s) in items:
        cx, cy = x + w // 2, y + h // 2
        if any(abs(cx - ox) <= radius and abs(cy - oy) <= radius
               for ox, oy in occupied):
            continue
        kept[card] = (x, y, w, h, s)
        occupied.append((cx, cy))
    return kept


# ── Hero: máscara de cor + OCR ────────────────────────────────────────────────

def _suit_masks(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """
    Máscaras booleanas por naipe sobre uma imagem HSV.
    Faixas calibradas para não colidir com a madeira da mesa (H 25-33)
    nem com o feltro olive do fundo.
    """
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return {
        "c": (H >= 45) & (H <= 85) & (S > 120) & (V > 70),    # verde
        "d": (H >= 95) & (H <= 135) & (S > 120) & (V > 70),   # azul
        "h": ((H <= 10) | (H >= 170)) & (S > 140) & (V > 70), # vermelho
        "s": (V < 55),                                          # preto
    }


def read_hero_cards(mesa: np.ndarray, ocr) -> list[str]:
    """
    Lê as 2 hole cards do hero. Retorna 0–2 cartas, ex: ['Qc', 'Qh'].
    `ocr` é a instância RapidOCR compartilhada do pipeline.

    Passos:
    1. Gate de presença: cartas têm um glifo de rank branco grande;
       o avatar do hero (visível quando ele foldou) não tem.
    2. Localiza o par de cartas pela máscara de cores vivas e divide
       no meio — carta esquerda / carta direita.
    3. Por carta: naipe = classe de cor dominante; rank = OCR.
    """
    h, w = mesa.shape[:2]
    roi = mesa[_HERO_Y1:min(_HERO_Y2, h), _HERO_X1:min(_HERO_X2, w)]
    if roi.size == 0:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    white = (hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 90)
    if float(white.mean()) < _HERO_WHITE_MIN:
        return []

    # Bounding box das cartas pelas cores vivas + glifos brancos.
    # O preto NÃO entra aqui — sombras e barras de UI também são escuras
    # e inflariam o box; espadas são localizadas pelo glifo branco do rank.
    # Perfil de colunas com mínimo de 3 pixels e maior sequência contígua:
    # rejeita ruído isolado (fichas de aposta, texto de outros elementos).
    masks = _suit_masks(hsv)
    locate = masks["c"] | masks["d"] | masks["h"] | white

    # Gaps de até 20px são fundidos: uma carta de espadas (preta) não tem
    # pixels "vivos" no corpo, só o glifo e o pip — sem a fusão ela ficaria
    # de fora do box.
    col_ok = locate.sum(axis=0) >= 3
    run = _widest_merged_run(col_ok, max_gap=20)
    if run is None or run[1] - run[0] < 40:
        return []
    x_lo, x_hi = run

    row_ok = locate[:, x_lo:x_hi + 1].sum(axis=1) >= 3
    rows = np.where(row_ok)[0]
    if len(rows) < 20:
        return []
    y_lo, y_hi = int(rows[0]), int(rows[-1])

    # Fronteira entre as cartas: o meio do box NÃO serve — a carta esquerda
    # fica parcialmente coberta pela direita e é mais estreita, então o meio
    # cairia em cima do glifo direito. Usa-se o maior gap entre os dois
    # aglomerados de colunas brancas (os glifos de rank).
    # O split olha só o topo do box (40%): mais abaixo os pips brancos
    # entram na faixa e o maior gap passa a ser entre pip e borda — o split
    # caía no meio da carta direita e a fatia restante (só o pip) era
    # classificada como rank 'A' (visto na validação com gabarito).
    glyph_y2 = y_lo + int((y_hi - y_lo) * 0.72)
    split_y2 = y_lo + max(int((y_hi - y_lo) * 0.40), 12)
    x_mid = _glyph_gap_split(white[y_lo:split_y2, x_lo:x_hi + 1])
    x_mid = x_lo + x_mid if x_mid is not None else (x_lo + x_hi) // 2

    cards: list[str] = []
    for cx1, cx2 in ((x_lo, x_mid), (x_mid, x_hi + 1)):
        if cx2 - cx1 < 15:
            continue
        half_hsv = hsv[y_lo:y_hi + 1, cx1:cx2]
        half_masks = _suit_masks(half_hsv)

        suit, count = None, 0
        for s_name, m in half_masks.items():
            n = int(m.sum())
            if n > count:
                suit, count = s_name, n
        if suit is None or count < 200:
            continue

        # Rank: classifica a forma do glifo branco na parte superior da
        # metade (o glifo do rank; os pips ficam embaixo). OCR é fallback.
        gw = white[y_lo:glyph_y2, cx1:cx2].astype(np.uint8)

        # Mantém só o aglomerado de linhas do topo: na carta direita
        # (totalmente visível) o pip grande invade a janela e deformaria
        # a forma do glifo.
        row_runs = [r for r in _runs(gw.sum(axis=1) >= 2) if r[1] - r[0] >= 6]
        if row_runs:
            gw = gw[row_runs[0][0]:row_runs[0][1] + 1]
        rank = _classify_rank_glyph(_largest_component(gw))
        if rank is None:
            gys, gxs = np.where(gw)
            if len(gys) >= 20:
                pad = 3
                g_y1 = max(0, y_lo + int(gys.min()) - pad)
                g_y2 = min(roi.shape[0], y_lo + int(gys.max()) + pad)
                g_x1 = max(0, cx1 + int(gxs.min()) - pad)
                g_x2 = min(roi.shape[1], cx1 + int(gxs.max()) + pad)
                rank = _ocr_rank(roi[g_y1:g_y2, g_x1:g_x2], ocr)
        if rank:
            cards.append(rank + suit)

    return cards


def _runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Sequências contíguas de True. Retorna [(início, fim)] inclusivos."""
    idx = np.where(mask_1d)[0]
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0]
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, splits + 1)]


def _widest_merged_run(mask_1d: np.ndarray, max_gap: int) -> tuple[int, int] | None:
    """Como _runs, mas funde sequências separadas por gaps pequenos
    e retorna a mais larga."""
    runs = _runs(mask_1d)
    if not runs:
        return None
    merged = [runs[0]]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return max(merged, key=lambda r: r[1] - r[0])


def _glyph_gap_split(white_strip: np.ndarray) -> int | None:
    """
    Posição x (relativa à faixa) do maior gap entre os aglomerados de
    colunas brancas — a fronteira natural entre os glifos das duas cartas.
    Runs estreitos (<4px) são ruído e não contam como aglomerado.
    """
    runs = [r for r in _runs(white_strip.sum(axis=0) >= 2) if r[1] - r[0] >= 4]
    if len(runs) < 2:
        return None
    best_gap, split = 0, None
    for (_, e1), (s2, _) in zip(runs, runs[1:]):
        gap = s2 - e1
        if gap > best_gap:
            best_gap, split = gap, (e1 + s2) // 2
    return split


def _ocr_rank(card_crop: np.ndarray, ocr) -> str | None:
    """
    OCR do rank num recorte justo do glifo. Tenta cinza, CLAHE e
    invertido, com upscale 4x e 6x. Retorna '2'-'9'/'T'/'J'/'Q'/'K'/'A'.
    """
    if card_crop is None or card_crop.size == 0:
        return None

    gray = cv2.cvtColor(card_crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))

    for img in (gray, clahe.apply(gray), 255 - gray):
        for scale in (4, 6):
            big = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
            result, _ = ocr(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR))
            if not result:
                continue

            text = " ".join(r[1] for r in result if r[2] >= 0.15).upper()
            text = text.replace("10", "T")
            for old, new in _OCR_SUBSTITUTIONS.items():
                text = text.replace(old, new)

            m = _RANK_RE.search(text)
            if m:
                rank = "T" if m.group(1) == "10" else m.group(1)
                if rank in _VALID_RANKS:
                    return rank

    return None
