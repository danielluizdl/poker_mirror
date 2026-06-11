"""
Máquina de estados que rastreia mãos de poker para uma única mesa.

Fases de uma mão:
  IDLE     → aguardando nova mão (sem dealer btn ou mão recém terminada)
  POSTING  → blinds sendo postados, cartas ainda não distribuídas
  PREFLOP  → cartas do hero visíveis, sem board
  FLOP     → 3 cartas comunitárias visíveis
  TURN     → 4 cartas comunitárias visíveis
  RIVER    → 5 cartas comunitárias visíveis
  COMPLETE → mão encerrada (dealer moveu = nova mão começou)

Transições principais:
  IDLE     → POSTING  : dealer_btn detectado + chip de blind aparece
  POSTING  → PREFLOP  : cartas do hero aparecem no HERO_CARDS_ROI
  PREFLOP  → FLOP     : mudança visual significativa no ROI do board
  FLOP     → TURN     : nova mudança visual no ROI do board
  TURN     → RIVER    : nova mudança visual no ROI do board
  qualquer → COMPLETE : posição do dealer_btn muda (nova mão iniciou)
"""
from __future__ import annotations

import math
import cv2
import numpy as np
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from capture.table_regions import TableRegion, HERO_CARDS_ROI, ACTION_ROI
from vision.card_reader import read_board_detailed, read_hero_cards


# ── Fase ──────────────────────────────────────────────────────────────────────

class Phase(Enum):
    IDLE     = "idle"
    POSTING  = "posting"
    PREFLOP  = "preflop"
    FLOP     = "flop"
    TURN     = "turn"
    RIVER    = "river"
    COMPLETE = "complete"


# ── Estrutura de dados de uma mão ─────────────────────────────────────────────

@dataclass
class Hand:
    table_name:    str
    stakes:        dict          # {sb, bb, str, ante} em dinheiro real
    game:          str           # "NLHE"
    players:       list[dict]    # [{nick, stack, cx, cy}]
    dealer_pos:    tuple         # (cx, cy) do btn no início da mão
    blinds:        dict          # {sb: {value_text, pos}, bb: ..., str: ...}
    hero_nick:     str
    hero_cards:    list[str]     # ex: ["Ah", "Kd"] — preenchido pelo card reader
    board:         list[str]     # ex: ["7h","8c","9d"] — preenchido pelo card reader
    pot_by_street: dict          # {posting, preflop, flop, turn, river} → "X BB"
    frame_start:   int
    frame_end:     int
    actions_by_street: dict = field(default_factory=dict)
    # {street → nº de frames com movimento de fichas no ACTION_ROI}. Proxy de
    # "houve ação" naquela street (ver _infer_actions). Sem OCR de stack por
    # frame aqui, então NÃO é fold/call/raise ainda — é o sinal cru que o
    # futuro action detector vai classificar.

    def actions_seen(self) -> dict[str, bool]:
        """{street → True se algum movimento de aposta foi observado}."""
        return {s: c > 0 for s, c in self.actions_by_street.items()}

    def street_sequence(self) -> list[str]:
        order = ["posting", "preflop", "flop", "turn", "river"]
        return [s for s in order if s in self.pot_by_street]


# ── Detecção de conteúdo visual ───────────────────────────────────────────────

# ROI onde aparecem as cartas comunitárias (relativo à mesa 960x540)
_BOARD_Y1, _BOARD_Y2, _BOARD_X1, _BOARD_X2 = 185, 265, 220, 680

# Fração mínima de pixels do ROI que deve mudar (diff > 25) para indicar nova street
_BOARD_CHANGE_THRESHOLD = 0.08

# Saturação mínima (HSV) para considerar que há cartas do hero na região
_SAT_THRESHOLD = 55

# Fração mínima de pixels do ACTION_ROI que deve mudar entre dois frames para
# considerar que houve movimento de fichas (= ação) naquele frame.
_ACTION_CHANGE_THRESHOLD = 0.05


def _mean_saturation(roi: np.ndarray) -> float:
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def has_hero_cards(mesa: np.ndarray) -> bool:
    """Detecta se o hero tem cartas visíveis analisando saturação do ROI fixo."""
    x1, y1, x2, y2 = HERO_CARDS_ROI
    return _mean_saturation(mesa[y1:y2, x1:x2]) > _SAT_THRESHOLD


def dealer_center(mesa: np.ndarray, finder) -> Optional[tuple[int, int]]:
    """Retorna o centro do dealer_btn ou None."""
    btn = finder.find(mesa, "dealer_btn")
    if btn is None:
        return None
    return (btn[0] + btn[2] // 2, btn[1] + btn[3] // 2)


def _board_roi(mesa: np.ndarray) -> np.ndarray:
    return mesa[_BOARD_Y1:_BOARD_Y2, _BOARD_X1:_BOARD_X2]


def _action_roi(mesa: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = ACTION_ROI
    return mesa[y1:y2, x1:x2]


# ── Tracker de uma mesa ───────────────────────────────────────────────────────

class TableTracker:
    """
    Rastreia o estado de uma única mesa frame a frame.
    Instanciar um por mesa; chamar process() a cada frame relevante.
    """

    _BTN_MOVE_THRESHOLD = 45

    def __init__(self, table: TableRegion, finder, ocr):
        from vision.ocr_reader import read_pot, read_blinds, read_players, read_hero_nick
        self._table       = table
        self._finder      = finder
        self._ocr         = ocr
        self._read_pot    = read_pot
        self._read_blds   = read_blinds
        self._read_plyrs  = read_players
        self._read_hero   = read_hero_nick

        self._phase        = Phase.IDLE
        self._dealer_pos   = None
        self._hero_visible = False
        self._frame_start  = 0
        self._table_info   = {}
        self._players      = []
        self._blinds       = {}
        self._pot_street   = {}
        self._hero_nick    = "Hero"
        self._hero_votes: Counter = Counter()
        self._board_obs: list[tuple[int, str]] = []

        # Inferência de ações: conta frames com movimento de fichas por street.
        # Referência rolante (frame anterior) p/ detectar movimento entre frames.
        self._action_counts: Counter = Counter()
        self._action_ref_roi: Optional[np.ndarray] = None

        # Referência do board ROI no início da street atual.
        # Comparamos cada frame contra essa referência para detectar novas cartas.
        self._street_ref_roi: Optional[np.ndarray] = None

        self.completed: list[Hand] = []
        self._hand_num = 0

    # ── API pública ───────────────────────────────────────────────────────────

    def process(self, mesa: np.ndarray, frame_num: int,
                table_info: dict) -> Optional[Hand]:
        """
        Processa um frame de uma mesa.
        Retorna Hand quando uma mão é completada, senão None.
        """
        d_pos        = dealer_center(mesa, self._finder)
        hero_visible = has_hero_cards(mesa)

        completed = self._transition(mesa, frame_num, table_info, d_pos, hero_visible)

        if d_pos:
            self._dealer_pos = d_pos

        self._collect_cards(mesa)
        self._collect_actions(mesa)

        if completed:
            self.completed.append(completed)
        return completed

    # ── Máquina de estados ────────────────────────────────────────────────────

    def _transition(self, mesa, frame_num, table_info,
                    d_pos, hero_visible) -> Optional[Hand]:

        if self._phase == Phase.IDLE:
            if d_pos:
                blinds = self._read_blds(mesa, self._finder, self._ocr)
                if blinds.get("sb") or blinds.get("bb"):
                    self._start_hand(mesa, frame_num, table_info, d_pos, blinds)

        elif self._phase == Phase.POSTING:
            if hero_visible:
                self._phase = Phase.PREFLOP
                self._update_street_ref(mesa)
                pot = self._read_pot(mesa, self._finder, self._ocr)
                self._pot_street["preflop"] = pot
            elif self._dealer_moved(d_pos):
                return self._finish_and_restart(mesa, frame_num, table_info, d_pos)

        elif self._phase == Phase.PREFLOP:
            if self._board_street_changed(mesa):
                self._phase = Phase.FLOP
                self._update_street_ref(mesa)
                self._pot_street["flop"] = self._read_pot(mesa, self._finder, self._ocr)
            elif self._dealer_moved(d_pos):
                return self._finish_and_restart(mesa, frame_num, table_info, d_pos)

        elif self._phase == Phase.FLOP:
            if self._board_street_changed(mesa):
                self._phase = Phase.TURN
                self._update_street_ref(mesa)
                self._pot_street["turn"] = self._read_pot(mesa, self._finder, self._ocr)
            elif self._dealer_moved(d_pos):
                return self._finish_and_restart(mesa, frame_num, table_info, d_pos)

        elif self._phase == Phase.TURN:
            if self._board_street_changed(mesa):
                self._phase = Phase.RIVER
                self._update_street_ref(mesa)
                self._pot_street["river"] = self._read_pot(mesa, self._finder, self._ocr)
            elif self._dealer_moved(d_pos):
                return self._finish_and_restart(mesa, frame_num, table_info, d_pos)

        elif self._phase == Phase.RIVER:
            if self._dealer_moved(d_pos):
                return self._finish_and_restart(mesa, frame_num, table_info, d_pos)

        return None

    # ── Leitura de cartas (com votação entre frames) ──────────────────────────

    _HERO_READS_MAX = 8   # para de ler após N leituras completas do par

    def _collect_cards(self, mesa: np.ndarray) -> None:
        """
        Acumula leituras de cartas durante a mão. Cartas ficam visíveis por
        muitos frames; o voto majoritário em _finish_hand elimina erros de
        frames de animação ou oclusão momentânea.
        """
        if self._phase in (Phase.PREFLOP, Phase.FLOP, Phase.TURN, Phase.RIVER):
            if sum(self._hero_votes.values()) < self._HERO_READS_MAX:
                cards = read_hero_cards(mesa, self._ocr)
                if len(cards) == 2:
                    self._hero_votes[tuple(cards)] += 1

        if self._phase in (Phase.FLOP, Phase.TURN, Phase.RIVER):
            for card, x in read_board_detailed(mesa):
                self._board_obs.append((x, card))

    def _voted_hero_cards(self) -> list[str]:
        if not self._hero_votes:
            return []
        return list(self._hero_votes.most_common(1)[0][0])

    def _voted_board(self) -> list[str]:
        """
        Agrupa as observações por posição x (cartas do board ficam ~60px
        entre centros; gap > 25px separa slots) e tira o voto majoritário
        de cada slot, em ordem da esquerda para a direita.
        """
        if not self._board_obs:
            return []
        obs = sorted(self._board_obs)
        clusters: list[list[tuple[int, str]]] = [[obs[0]]]
        for x, card in obs[1:]:
            if x - clusters[-1][-1][0] > 25:
                clusters.append([])
            clusters[-1].append((x, card))

        board = []
        for cluster in clusters[:5]:
            counts = Counter(card for _, card in cluster)
            board.append(counts.most_common(1)[0][0])
        return board

    # ── Inferência de ações ───────────────────────────────────────────────────
    #
    # ADAPTADO de Review_Game/engine/hand_tracker.py:_infer_actions(), que
    # deduzia fold/call/raise dos deltas de stack lidos por OCR a cada frame.
    # Aqui NÃO há OCR de stack por frame, então usamos a heurística pedida:
    # action=True quando há mudança visual no ROI de ações (fichas se movendo).
    # Acumulamos, por street, quantos frames tiveram movimento — sinal cru que
    # o próximo passo (treino de um action detector) vai classificar em
    # fold/call/raise/check.

    _PHASE_TO_STREET = {
        Phase.PREFLOP: "preflop",
        Phase.FLOP:    "flop",
        Phase.TURN:    "turn",
        Phase.RIVER:   "river",
    }

    def _current_street(self) -> Optional[str]:
        return self._PHASE_TO_STREET.get(self._phase)

    def _collect_actions(self, mesa: np.ndarray) -> None:
        """Conta frames com movimento de fichas no ACTION_ROI da street atual."""
        street = self._current_street()
        if street is None:
            self._action_ref_roi = None
            return
        roi = _action_roi(mesa)
        if roi.size == 0:
            return
        if self._action_ref_roi is None or roi.shape != self._action_ref_roi.shape:
            self._action_ref_roi = roi.copy()
            return
        diff    = cv2.absdiff(roi, self._action_ref_roi)
        changed = float((diff > 25).mean())
        if changed > _ACTION_CHANGE_THRESHOLD:
            self._action_counts[street] += 1
        self._action_ref_roi = roi.copy()   # referência rolante (frame anterior)

    def _infer_actions(self) -> dict[str, int]:
        """Retorna {street → nº de frames com ação} na ordem das streets jogadas."""
        order = ["preflop", "flop", "turn", "river"]
        return {s: self._action_counts[s] for s in order if self._action_counts.get(s)}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _board_street_changed(self, mesa: np.ndarray) -> bool:
        """
        Compara o ROI atual do board com a referência salva no início da street.
        Retorna True se uma mudança significativa for detectada (nova street).
        """
        roi = _board_roi(mesa)
        if roi.size == 0:
            return False
        if self._street_ref_roi is None or roi.shape != self._street_ref_roi.shape:
            self._street_ref_roi = roi.copy()
            return False
        diff    = cv2.absdiff(roi, self._street_ref_roi)
        changed = float((diff > 25).mean())
        return changed > _BOARD_CHANGE_THRESHOLD

    def _update_street_ref(self, mesa: np.ndarray) -> None:
        """Atualiza a referência do board ROI para a street atual."""
        self._street_ref_roi = _board_roi(mesa).copy()
        # Zera a referência de ações: a animação de virada de carta não deve
        # ser contada como movimento de fichas da nova street.
        self._action_ref_roi = None

    def _dealer_moved(self, new_pos: Optional[tuple]) -> bool:
        if new_pos is None or self._dealer_pos is None:
            return False
        dist = math.hypot(
            new_pos[0] - self._dealer_pos[0],
            new_pos[1] - self._dealer_pos[1],
        )
        return dist > self._BTN_MOVE_THRESHOLD

    def _start_hand(self, mesa, frame_num, table_info, d_pos, blinds):
        self._phase          = Phase.POSTING
        self._dealer_pos     = d_pos
        self._frame_start    = frame_num
        self._hero_visible   = False
        self._pot_street     = {}
        self._table_info     = table_info
        self._blinds         = blinds
        self._street_ref_roi = None
        self._hero_votes     = Counter()
        self._board_obs      = []
        self._action_counts  = Counter()
        self._action_ref_roi = None
        self._players        = self._read_plyrs(mesa, self._ocr)
        self._hero_nick      = self._read_hero(mesa, self._ocr)
        pot = self._read_pot(mesa, self._finder, self._ocr)
        if pot:
            self._pot_street["posting"] = pot
        self._hand_num += 1

    def _finish_hand(self, frame_num: int) -> Hand:
        self._phase = Phase.IDLE
        info = self._table_info
        return Hand(
            table_name    = info.get("table_name", self._table.name),
            stakes        = {k: info.get(k, 0.0) for k in ("sb", "bb", "str", "ante")},
            game          = info.get("game", "NLHE"),
            players       = list(self._players),
            dealer_pos    = self._dealer_pos,
            blinds        = dict(self._blinds),
            hero_nick     = self._find_hero_nick(),
            hero_cards    = self._voted_hero_cards(),
            board         = self._voted_board(),
            pot_by_street = dict(self._pot_street),
            frame_start   = self._frame_start,
            frame_end     = frame_num,
            actions_by_street = self._infer_actions(),
        )

    def _finish_and_restart(self, mesa, frame_num, table_info, d_pos) -> Hand:
        hand = self._finish_hand(frame_num)
        blinds = self._read_blds(mesa, self._finder, self._ocr)
        self._start_hand(mesa, frame_num, table_info, d_pos, blinds)
        return hand

    def _find_hero_nick(self) -> str:
        return self._hero_nick
