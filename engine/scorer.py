"""
Scorer: compara mãos extraídas por visão contra um gabarito (ground truth).

PORTADO de Capturer_Hand/src/scorer.py.

  NOTA DE PORTABILIDADE: o projeto Capturer_Hand não está disponível neste
  ambiente (container remoto isolado). Esta versão foi reconstruída a partir
  da especificação ("o scorer original compara board_cards, hole_cards,
  street_sequence, winner, total_pot") e adaptada para receber objetos
  `engine.hand_tracker.Hand` de um lado e `engine.gabarito_parser.GabaritoHand`
  do outro. Ao revisar localmente, compare com o scorer original.

Cada campo gera um score em [0, 1]. O score da mão é a média dos campos
COMPARÁVEIS (campos que o gabarito não informa, ou que a visão ainda não
extrai — como `winner` —, são marcados e excluídos da média, não contam
como zero, para que o número reflita o que de fato foi medido).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from engine.hand_tracker import Hand
from engine.gabarito_parser import GabaritoHand, normalize_card


# ── Helpers de normalização ───────────────────────────────────────────────────

def _norm_list(cards: list[str]) -> list[str]:
    out = []
    for c in cards or []:
        if not c or "?" in c:
            continue
        out.append(normalize_card(c))
    return out


def _parse_pot(pot_str: str | None) -> tuple[float, str] | None:
    """'7,5 BB' → (7.5, 'BB'); '$1.25' → (1.25, '$'). None se ilegível."""
    if not pot_str:
        return None
    unit = "BB" if "bb" in pot_str.lower() else ("$" if "$" in pot_str else "BB")
    m = re.search(r"([\d]+(?:[.,]\d+)?)", pot_str)
    if not m:
        return None
    return (float(m.group(1).replace(",", ".")), unit)


def _hand_total_pot(hand: Hand) -> tuple[float, str] | None:
    final = (
        hand.pot_by_street.get("river")
        or hand.pot_by_street.get("turn")
        or hand.pot_by_street.get("flop")
        or hand.pot_by_street.get("preflop")
        or hand.pot_by_street.get("posting")
    )
    return _parse_pot(final)


def _post_preflop_streets(streets: list[str]) -> list[str]:
    """Remove 'posting' e mantém a ordem canônica das streets de jogo."""
    order = ["preflop", "flop", "turn", "river"]
    present = set(streets)
    return [s for s in order if s in present]


# ── Scores por campo ──────────────────────────────────────────────────────────

def _score_set(got: list[str], exp: list[str]) -> float | None:
    """Fração de cartas esperadas encontradas (independente de ordem)."""
    if not exp:
        return None
    if not got:
        return 0.0
    g = list(got)
    hit = 0
    for c in exp:
        if c in g:
            g.remove(c)
            hit += 1
    return hit / len(exp)


def _score_seq(got: list[str], exp: list[str]) -> float | None:
    """Fração de posições corretas (sensível à ordem), normalizada pelo esperado."""
    if not exp:
        return None
    if not got:
        return 0.0
    hit = sum(1 for i, c in enumerate(exp) if i < len(got) and got[i] == c)
    return hit / len(exp)


def _score_streets(got: list[str], exp: list[str]) -> float | None:
    if not exp:
        return None
    g, e = set(got), set(exp)
    if not e:
        return None
    return len(g & e) / len(e)


def _score_pot(got: tuple[float, str] | None,
               exp: tuple[float, str] | None,
               bb_value: float | None = None,
               tol: float = 0.10) -> float | None:
    if exp is None:
        return None
    if got is None:
        return 0.0
    gv, gu = got
    ev, eu = exp
    if gu != eu:
        # Converte BB → $ (ou vice-versa) usando o stake da mesa, se conhecido.
        if bb_value and gu == "BB" and eu == "$":
            gv, gu = gv * bb_value, "$"
        elif bb_value and gu == "$" and eu == "BB":
            gv, gu = gv / bb_value, "BB"
        else:
            return None      # sem stake conhecido → não comparável
    if ev == 0:
        return 1.0 if gv == 0 else 0.0
    return 1.0 if abs(gv - ev) <= tol * max(abs(ev), 1e-9) else 0.0


def _score_winner(got: str | None, exp: str | None) -> float | None:
    if not exp:
        return None
    if not got:
        return None          # visão ainda não extrai vencedor → não medido
    return 1.0 if got.strip().lower() == exp.strip().lower() else 0.0


# ── Resultado ─────────────────────────────────────────────────────────────────

@dataclass
class HandScore:
    hand_id:    str
    fields:     dict[str, float | None]   # nome → score ou None (não medido)
    details:    dict[str, str] = field(default_factory=dict)

    @property
    def total(self) -> float:
        vals = [v for v in self.fields.values() if v is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def measured_fields(self) -> list[str]:
        return [k for k, v in self.fields.items() if v is not None]

    def line(self) -> str:
        parts = []
        for k, v in self.fields.items():
            parts.append(f"{k}={'--' if v is None else f'{v:.2f}'}")
        return f"[{self.hand_id}] total={self.total:.2f}  " + " ".join(parts)


def score_hand(hand: Hand, gab: GabaritoHand,
               winner: str | None = None) -> HandScore:
    """
    Compara uma Hand (visão) contra uma GabaritoHand.

    `winner`: o tracker atual não extrai o vencedor; passe-o aqui se tiver
    de outra fonte. Sem isso, o campo winner fica marcado como não-medido.
    """
    got_board  = _norm_list(hand.board)
    exp_board  = _norm_list(gab.board_cards)
    got_hole   = _norm_list(hand.hero_cards)
    exp_hole   = _norm_list(gab.hole_cards)
    got_str    = _post_preflop_streets(hand.street_sequence())
    exp_str    = _post_preflop_streets(gab.streets)

    bb_value = (hand.stakes or {}).get("bb") or None

    fields: dict[str, float | None] = {
        "board":   _score_seq(got_board, exp_board),
        "hole":    _score_set(got_hole, exp_hole),
        "streets": _score_streets(got_str, exp_str),
        "winner":  _score_winner(winner, gab.winner),
        "pot":     _score_pot(_hand_total_pot(hand), gab.total_pot, bb_value),
    }

    details = {
        "board":   f"got={got_board} exp={exp_board}",
        "hole":    f"got={got_hole} exp={exp_hole}",
        "streets": f"got={got_str} exp={exp_str}",
        "winner":  f"got={winner} exp={gab.winner}",
        "pot":     f"got={_hand_total_pot(hand)} exp={gab.total_pot}",
    }
    return HandScore(hand_id=gab.hand_id, fields=fields, details=details)


# ── Casamento de mãos ↔ gabarito ──────────────────────────────────────────────

def _similarity(hand: Hand, gab: GabaritoHand) -> float:
    """Similaridade grosseira p/ parear: board + hole + mesa."""
    s = 0.0
    s += (_score_seq(_norm_list(hand.board), _norm_list(gab.board_cards)) or 0) * 2
    s += (_score_set(_norm_list(hand.hero_cards), _norm_list(gab.hole_cards)) or 0)
    if gab.table_name and hand.table_name == gab.table_name:
        s += 0.5
    return s


def match_hands(hands: list[Hand],
                gabarito: list[GabaritoHand]) -> list[tuple[Hand | None, GabaritoHand]]:
    """
    Pareia cada mão do gabarito com a Hand de visão mais parecida (guloso,
    sem reaproveitar uma mesma Hand). Gabaritos sem par recebem (None, gab).
    """
    used: set[int] = set()
    pairs: list[tuple[Hand | None, GabaritoHand]] = []
    for gab in gabarito:
        best_i, best_s = None, 0.0
        for i, h in enumerate(hands):
            if i in used:
                continue
            sc = _similarity(h, gab)
            if sc > best_s:
                best_i, best_s = i, sc
        if best_i is not None and best_s > 0:
            used.add(best_i)
            pairs.append((hands[best_i], gab))
        else:
            pairs.append((None, gab))
    return pairs


# ── Relatório agregado ────────────────────────────────────────────────────────

@dataclass
class ScoreReport:
    scores: list[HandScore]
    unmatched: int = 0

    @property
    def mean_total(self) -> float:
        return sum(s.total for s in self.scores) / len(self.scores) if self.scores else 0.0

    def field_means(self) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for s in self.scores:
            for k, v in s.fields.items():
                if v is not None:
                    out.setdefault(k, []).append(v)
        return {k: sum(v) / len(v) for k, v in out.items()}

    def summary(self) -> str:
        lines = [s.line() for s in self.scores]
        lines.append("")
        lines.append(f"Mãos pareadas: {len(self.scores)}  (sem par: {self.unmatched})")
        lines.append(f"Score médio:   {self.mean_total:.3f}")
        fm = self.field_means()
        lines.append("Por campo:     " +
                     "  ".join(f"{k}={v:.2f}" for k, v in fm.items()))
        return "\n".join(lines)


def score_all(hands: list[Hand], gabarito: list[GabaritoHand],
              winners: dict[str, str] | None = None) -> ScoreReport:
    """
    Pareia e pontua todas as mãos contra o gabarito.
    `winners`: mapa opcional hand_id → nick do vencedor (fonte externa).
    """
    winners = winners or {}
    scores, unmatched = [], 0
    for hand, gab in match_hands(hands, gabarito):
        if hand is None:
            scores.append(HandScore(
                hand_id=gab.hand_id,
                fields={"board": 0.0, "hole": 0.0, "streets": 0.0,
                        "winner": None, "pot": None},
                details={"_": "sem mão de visão correspondente"},
            ))
            unmatched += 1
        else:
            scores.append(score_hand(hand, gab, winner=winners.get(gab.hand_id)))
    return ScoreReport(scores=scores, unmatched=unmatched)
