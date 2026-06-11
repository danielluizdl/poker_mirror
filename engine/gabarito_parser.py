"""
Parser de gabarito (ground truth) para validação do pipeline de visão.

PORTADO de Capturer_Hand/src/gabarito_parser.py.

  NOTA DE PORTABILIDADE: o projeto Capturer_Hand não está disponível neste
  ambiente (container remoto isolado). Esta versão foi reconstruída a partir
  da especificação da tarefa e adaptada ao formato de hand history usado
  aqui (mesmo formato PokerStars que `output/hh_writer.py` emite e que o
  GGPoker/WPT Global exporta). Ao revisar localmente, compare com o
  `gabarito_parser.py` original e ajuste o que divergir.

O "gabarito" é a hand history REAL — exportada pelo cliente de poker, ou
escrita à mão a partir da observação do vídeo. O scorer compara as mãos
extraídas por visão (`engine.hand_tracker.Hand`) contra estas mãos de
referência para medir a acurácia do reconhecimento.

Formato aceito (uma ou mais mãos, separadas por linha em branco):

    PokerStars Hand #N: Hold'em No Limit ($0.05/$0.10/$0.20) - <data>
    Table 'NOME' 9-max Seat #X is the button
    Seat i: nick ($x in chips)
    nick: posts small blind $0.05
    *** HOLE CARDS ***
    Dealt to HERO [Ah Kd]
    *** FLOP *** [7h 8c 9d]
    *** TURN *** [7h 8c 9d] [2s]
    *** RIVER *** [7h 8c 9d] [2s] [Jc]
    *** SUMMARY ***
    Total pot $X | ...
    Seat i: nick ... and won ($X)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


# ── Estrutura de uma mão de gabarito ──────────────────────────────────────────

@dataclass
class GabaritoHand:
    hand_id:     str
    table_name:  str
    hole_cards:  list[str]            # cartas do hero, ex: ["Ah", "Kd"]
    board_cards: list[str]            # comunitárias, ex: ["7h","8c","9d","2s","Jc"]
    streets:     list[str]            # ["preflop","flop","turn","river"] presentes
    winner:      str | None           # nick do vencedor, se conhecido
    total_pot:   tuple[float, str] | None   # (valor, unidade) — ("$"|"BB")
    hero_nick:   str | None = None
    actions:     list[str] = field(default_factory=list)  # linhas de ação cruas


# ── Normalização de cartas ────────────────────────────────────────────────────

_RANKS = set("23456789TJQKA")
_SUITS = set("cdhs")


def normalize_card(card: str) -> str:
    """'as' → 'As', '10H' → 'Th', 'tc' → 'Tc'. Rank maiúsculo, naipe minúsculo."""
    c = card.strip().replace("10", "T")
    if len(c) < 2:
        return c
    rank, suit = c[:-1].upper(), c[-1].lower()
    if rank == "10":
        rank = "T"
    return f"{rank}{suit}"


def _extract_cards(text: str) -> list[str]:
    """Extrai todas as cartas válidas de um trecho como '[7h 8c 9d]'."""
    out = []
    for tok in re.findall(r"\b(10|[2-9TJQKA])([cdhs])\b", text, re.IGNORECASE):
        rank = "T" if tok[0] == "10" else tok[0].upper()
        out.append(f"{rank}{tok[1].lower()}")
    return out


# ── Parsing ───────────────────────────────────────────────────────────────────

_HEADER_RE = re.compile(r"Hand\s+#(\S+?):", re.IGNORECASE)
_TABLE_RE  = re.compile(r"Table\s+'([^']+)'")
_DEALT_RE  = re.compile(r"Dealt to\s+(\S+)\s+\[([^\]]+)\]")
_POT_RE    = re.compile(r"Total pot\s+\$?([\d.,]+)\s*(BB)?", re.IGNORECASE)
_WON_RE    = re.compile(r"^Seat\s+\d+:\s+(\S+).*?(?:won|collected)", re.IGNORECASE)

# Linhas de ação no formato PokerStars (presentes só em HH real, não na gerada).
_ACTION_RE = re.compile(
    r"^(\S+):\s+(folds|checks|calls|bets|raises)\b", re.IGNORECASE
)


def parse_hand_block(block: str) -> GabaritoHand | None:
    """Converte um bloco de texto de UMA mão em GabaritoHand. None se inválido."""
    lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None

    header = lines[0]
    m_id   = _HEADER_RE.search(header)
    if not m_id:
        return None
    hand_id = m_id.group(1)

    table_name = ""
    hole_cards: list[str] = []
    hero_nick: str | None = None
    board_cards: list[str] = []
    streets: list[str] = ["preflop"]   # toda mão tem preflop
    winner: str | None = None
    total_pot: tuple[float, str] | None = None
    actions: list[str] = []

    for ln in lines:
        if mt := _TABLE_RE.search(ln):
            table_name = mt.group(1)

        if md := _DEALT_RE.search(ln):
            hero_nick  = md.group(1)
            hole_cards = _extract_cards(md.group(2))

        up = ln.upper()
        if "*** FLOP ***" in up:
            streets.append("flop")
            board_cards = _extract_cards(ln)[:3]
        elif "*** TURN ***" in up:
            streets.append("turn")
            cards = _extract_cards(ln)
            if len(cards) >= 4:
                board_cards = cards[:4]
        elif "*** RIVER ***" in up:
            streets.append("river")
            cards = _extract_cards(ln)
            if len(cards) >= 5:
                board_cards = cards[:5]

        if mp := _POT_RE.search(ln):
            val  = float(mp.group(1).replace(",", "."))
            unit = "BB" if mp.group(2) else "$"
            total_pot = (val, unit)

        if mw := _WON_RE.search(ln):
            winner = mw.group(1)

        if _ACTION_RE.match(ln):
            actions.append(ln.strip())

    return GabaritoHand(
        hand_id     = hand_id,
        table_name  = table_name,
        hole_cards  = hole_cards,
        board_cards = board_cards,
        streets     = streets,
        winner      = winner,
        total_pot   = total_pot,
        hero_nick   = hero_nick,
        actions     = actions,
    )


def parse_gabarito(text: str) -> list[GabaritoHand]:
    """Parseia um gabarito inteiro (várias mãos) em lista de GabaritoHand."""
    # Quebra em blocos: cada mão começa numa linha de cabeçalho "... Hand #".
    blocks: list[list[str]] = []
    for ln in text.splitlines():
        if _HEADER_RE.search(ln) and "Hand #" in ln:
            blocks.append([ln])
        elif blocks:
            blocks[-1].append(ln)

    hands = []
    for b in blocks:
        h = parse_hand_block("\n".join(b))
        if h:
            hands.append(h)
    return hands


def parse_gabarito_file(path: str | Path) -> list[GabaritoHand]:
    """Lê e parseia um arquivo de gabarito."""
    return parse_gabarito(Path(path).read_text(encoding="utf-8", errors="replace"))
