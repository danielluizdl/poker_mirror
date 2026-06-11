"""
Gera hand history no formato PokerStars a partir de objetos Hand.

Formato de saída (exemplo):
  PokerStars Hand #1: Hold'em No Limit ($0.05/$0.10/$0.20) - 2026/05/18 00:00:00
  Table 'HL3409' 9-max Seat #? is the button
  Seat 1: dLzinN (186 BB in chips)
  ...
  dLzinN: posts small blind $0.05
  dLzinN: posts big blind $0.10
  dLzinN: posts straddle $0.20
  *** HOLE CARDS ***
  Dealt to dLzinN [?? ??]
  *** FLOP *** [?? ?? ??]
  *** TURN *** [?? ?? ??] [??]
  *** RIVER *** [?? ?? ??] [??] [??]
  *** SUMMARY ***
  Total pot X BB
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

from engine.hand_tracker import Hand
from vision.ocr_reader import assign_blind_nicks


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bb_to_cash(bb_str: str | None, bb_size: float) -> str:
    """Converte '12,5 BB' → '$1.25' usando o tamanho do BB em dinheiro real."""
    if not bb_str:
        return "$0.00"
    m = re.search(r"([\d][,.\d]*)", bb_str)
    if not m:
        return "$0.00"
    val = float(m.group(1).replace(",", "."))
    return f"${val * bb_size:.2f}"


def _seat_lines(players: list[dict], bb_size: float) -> list[str]:
    """Gera as linhas 'Seat N: Nick (X in chips)'."""
    lines = []
    for i, p in enumerate(players, start=1):
        stack_str = p.get("stack", "0BB")
        m = re.search(r"([\d][,.\d]*)", stack_str)
        chips = float(m.group(1).replace(",", ".")) * bb_size if m else 0.0
        lines.append(f"Seat {i}: {p['nick']} (${chips:.2f} in chips)")
    return lines


def _blind_lines(blinds: dict, stakes: dict) -> list[str]:
    """Gera as linhas de posting de blinds."""
    lines = []
    mapping = [
        ("sb",  "posts small blind",  stakes.get("sb",  0.05)),
        ("bb",  "posts big blind",    stakes.get("bb",  0.10)),
        ("str", "posts straddle",     stakes.get("str", 0.20)),
    ]
    for role, action, amount in mapping:
        b = blinds.get(role)
        if b:
            # Tenta pegar o nick do jogador no assento do blind
            nick = b.get("nick", role.upper())
            lines.append(f"{nick}: {action} ${amount:.2f}")
    return lines


def _find_nick_for_blind(blind_info: dict, players: list[dict]) -> str:
    """Retorna o nick do jogador mais próximo da posição do chip de blind."""
    if not blind_info or not players:
        return "?"
    bx = blind_info.get("cx", 0)
    by = blind_info.get("cy", 0)
    best = min(players, key=lambda p: (p.get("cx", 0) - bx)**2 + (p.get("cy", 0) - by)**2)
    return best.get("nick", "?")


# ── Formatação de uma mão ─────────────────────────────────────────────────────

def _button_seat(hand: Hand) -> int | None:
    """Assento (1-based) do jogador mais próximo do dealer button detectado."""
    if not hand.players or not hand.dealer_pos:
        return None
    dx, dy = hand.dealer_pos
    best_i, best_d = None, float("inf")
    for i, p in enumerate(hand.players, start=1):
        d = (p.get("cx", 0) - dx) ** 2 + (p.get("cy", 0) - dy) ** 2
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def _final_pot_bb(hand: Hand) -> str | None:
    for street in ("river", "turn", "flop", "preflop", "posting"):
        if hand.pot_by_street.get(street):
            return hand.pot_by_street[street]
    return None


def format_hand(hand: Hand, hand_num: int, timestamp: datetime | None = None) -> str:
    """
    Formata uma mão no padrão PokerStars — mesmo formato do gabarito real
    (tests/gabarito_real.txt). Campos que a visão ainda não extrai (ações
    por jogador, showdown, winner) são omitidos sem quebrar o formato.
    """
    ts   = timestamp or datetime.now()
    bb   = hand.stakes.get("bb", 0.10)
    sb   = hand.stakes.get("sb", 0.05)
    st   = hand.stakes.get("str", 0.20)
    ante = hand.stakes.get("ante", 0.0)

    lines: list[str] = []

    # Cabeçalho — ante entre parênteses, como no cliente: $0.05/$0.10/$0.20(0.05)
    stakes_str = f"${sb:.2f}/${bb:.2f}/${st:.2f}"
    if ante:
        stakes_str += f"({ante:.2f})"
    lines.append(
        f"PokerStars Hand #{hand_num}: Hold'em No Limit "
        f"({stakes_str}) - {ts.strftime('%Y/%m/%d %H:%M:%S')} ET"
    )

    n_seats = len(hand.players) or 8
    btn     = _button_seat(hand)
    btn_str = f"Seat #{btn}" if btn else "Seat #1"
    lines.append(f"Table '{hand.table_name}' {n_seats}-max {btn_str} is the button")

    # Assentos
    lines.extend(_seat_lines(hand.players, bb))

    # Antes (todos os jogadores postam)
    if ante:
        for p in hand.players:
            lines.append(f"{p['nick']}: posts the ante ${ante:.2f}")

    enriched_blinds = assign_blind_nicks(hand.blinds, hand.players)
    lines.extend(_blind_lines(enriched_blinds, hand.stakes))

    # Hole cards
    lines.append("*** HOLE CARDS ***")
    cards_str = " ".join(hand.hero_cards) if hand.hero_cards else "?? ??"
    lines.append(f"Dealt to {hand.hero_nick} [{cards_str}]")

    # Streets
    board   = hand.board
    streets = hand.street_sequence()
    if "flop" in streets or len(board) >= 3:
        flop = " ".join(board[:3]) if len(board) >= 3 else "?? ?? ??"
        lines.append(f"*** FLOP *** [{flop}]")

    if "turn" in streets or len(board) >= 4:
        flop = " ".join(board[:3]) if len(board) >= 3 else "?? ?? ??"
        turn = board[3] if len(board) >= 4 else "??"
        lines.append(f"*** TURN *** [{flop}] [{turn}]")

    if "river" in streets or len(board) >= 5:
        flop = " ".join(board[:3]) if len(board) >= 3 else "?? ?? ??"
        turn = board[3] if len(board) >= 4 else "??"
        river = board[4] if len(board) >= 5 else "??"
        lines.append(f"*** RIVER *** [{flop}] [{turn}] [{river}]")

    # Sumário
    lines.append("*** SUMMARY ***")
    pot_bb = _final_pot_bb(hand)
    pot    = _bb_to_cash(pot_bb, bb) if pot_bb else "$?"
    lines.append(f"Total pot {pot} | Rake $0.00")
    if board:
        lines.append(f"Board [{' '.join(board)}]")
    lines.append("")

    return "\n".join(lines)


# ── Escritor de arquivo ───────────────────────────────────────────────────────

class HandHistoryWriter:
    def __init__(self, output_path: str | Path):
        self.path     = Path(output_path)
        self._counter = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def write(self, hand: Hand, timestamp: datetime | None = None) -> int:
        self._counter += 1
        text = format_hand(hand, self._counter, timestamp)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")
        return self._counter

    def write_many(self, hands: Iterable[Hand]) -> int:
        for hand in hands:
            self.write(hand)
        return self._counter
