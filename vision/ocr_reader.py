"""
Lê valores de texto das regiões de cada mesa usando OCR.

Funções principais:
  read_pot(mesa, finder, ocr)    -> "12,5 BB" | None
  read_blinds(mesa, finder, ocr) -> {'sb': {...}, 'bb': {...}, 'str': {...}}
  read_players(mesa, ocr)        -> [{'nick': ..., 'stack': ..., 'cx': ..., 'cy': ...}]
"""
import re
import math
import cv2
import numpy as np

_VALUE_BB = re.compile(r'([\d][,.\d]*)\s*BB', re.IGNORECASE)
_STACK_RE  = re.compile(r'^[\d][,.\d]*\s*BB$', re.IGNORECASE)
_IGNORE    = re.compile(
    r'pote|total|nexa|poker|jackpot|maos|log|passar|desistir'
    r'|pagar|aumentar|postar|chamar|allin|all.in|straddle'
    r'|flips|\$|--|nlhe|hl\d|0\.0[0-9]|timer', re.IGNORECASE
)

# Área central da mesa onde ficam as fichas do pot (não são blinds)
_POT_ZONE_X = (320, 640)   # x1, x2 relativo à mesa 960px
_POT_ZONE_Y = (170, 340)   # y1, y2 relativo à mesa 540px


# ── Pot ───────────────────────────────────────────────────────────────────────

_NUM_PREFIX = re.compile(r'^([\d][\d.,]*)')


def read_pot(mesa: np.ndarray, finder, ocr) -> str | None:
    """
    Lê o valor do pote lendo o texto à direita do template pot_label.

    O RapidOCR fragmenta "47,1 BB" em caixas sobrepostas ['47,', '7,1',
    'BB']; juntar tudo e procurar o número grudado em 'BB' devolvia o
    fragmento errado ('7,1') de forma sistemática. O valor começa logo
    após o rótulo, então vale o fragmento numérico mais à ESQUERDA.
    """
    crop = finder.crop_right_of(mesa, "pot_label", offset_x=4, width=220, height=26)
    if crop is None or crop.size == 0:
        return None
    result, _ = ocr(crop)
    if not result:
        return None

    frags = sorted(result, key=lambda r: min(p[0] for p in r[0]))
    text_all = " ".join(r[1] for r in frags)
    if "BB" not in text_all.upper():
        return None
    for r in frags:
        m = _NUM_PREFIX.match(r[1].strip())
        if m:
            return f"{m.group(1).rstrip(',.')} BB"
    return None


# ── Blinds ────────────────────────────────────────────────────────────────────

def _in_pot_zone(cx: float, cy: float) -> bool:
    """Retorna True se o ponto está na área central (pot), não num assento."""
    return (_POT_ZONE_X[0] < cx < _POT_ZONE_X[1] and
            _POT_ZONE_Y[0] < cy < _POT_ZONE_Y[1])


def _ccw_angle_from(origin_angle: float, target_angle: float) -> float:
    """Distância angular counter-clockwise de origin até target (0–2π)."""
    return (origin_angle - target_angle) % (2 * math.pi)


def read_blinds(mesa: np.ndarray, finder, ocr) -> dict:
    """
    Encontra os chips de SB, BB e STR na mesa.

    Cada template (sb_label, bb_label, str_label) já contém o valor visual
    específico do blind, então o papel (SB/BB/STR) vem do nome do template.
    Se houver múltiplos matches do mesmo template, escolhe o mais próximo
    do dealer button em distância linear (descartando fichas na pot zone).
    """
    h, w = mesa.shape[:2]
    cx_table, cy_table = w / 2, h / 2

    # Dealer button — referência de posição
    btn     = finder.find(mesa, "dealer_btn")
    btn_cx  = (btn[0] + btn[2] / 2) if btn else cx_table
    btn_cy  = (btn[1] + btn[3] / 2) if btn else cy_table

    result = {}
    for name in ("sb_label", "bb_label", "str_label"):
        role    = name.replace("_label", "")
        matches = finder.find_all(mesa, name)

        # Filtra fichas na área central (pot zone)
        valid = []
        for (x, y, tw, th) in matches:
            chip_cx = x + tw / 2
            chip_cy = y + th / 2
            if not _in_pot_zone(chip_cx, chip_cy):
                valid.append((x, y, tw, th))

        if not valid:
            continue

        # Se houver mais de um match, pega o mais próximo do dealer btn
        def dist_to_btn(m):
            return math.hypot(m[0] + m[2]/2 - btn_cx, m[1] + m[3]/2 - btn_cy)

        x, y, tw, th = min(valid, key=dist_to_btn)

        # OCR no recorte do chip para confirmar/ler o valor
        crop       = mesa[max(0, y):y + th, max(0, x):x + tw]
        res, _     = ocr(crop)
        value_text = " ".join(r[1] for r in res).strip() if res else ""

        result[role] = {
            "pos":        (x, y, tw, th),
            "cx":         x + tw / 2,
            "cy":         y + th / 2,
            "value_text": value_text,
        }

    return result


# ── Players ───────────────────────────────────────────────────────────────────

def read_players(mesa: np.ndarray, ocr) -> list[dict]:
    """
    Lê todos os pares (nick, stack) visíveis na mesa.
    Agrupa por proximidade vertical: stack abaixo do nick, mesmo eixo X.
    """
    result, _ = ocr(mesa)
    if not result:
        return []

    items = []
    for box, text, score in result:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        cy = (min(ys) + max(ys)) / 2
        cx = (min(xs) + max(xs)) / 2
        if _IGNORE.search(text):
            continue
        is_stack = bool(_STACK_RE.match(text.strip()))
        items.append({"text": text.strip(), "cx": cx, "cy": cy,
                      "is_stack": is_stack})

    stacks    = [i for i in items if i["is_stack"]]
    nicks     = [i for i in items if not i["is_stack"]]
    used      = set()
    players   = []

    for st in stacks:
        best, best_d = None, 9999
        for ni in nicks:
            if id(ni) in used:
                continue
            dy = st["cy"] - ni["cy"]
            dx = abs(st["cx"] - ni["cx"])
            if 0 < dy < 45 and dx < 130:
                d = dy + dx * 0.3
                if d < best_d:
                    best, best_d = ni, d
        if best:
            used.add(id(best))
            players.append({
                "nick":  best["text"],
                "stack": st["text"],
                "cx":    st["cx"],
                "cy":    st["cy"],
            })

    return players


# ── Hero ──────────────────────────────────────────────────────────────────────

def read_hero_nick(mesa: np.ndarray, ocr) -> str:
    """Lê o nick do hero direto do ROI fixo na posição inferior da mesa."""
    from capture.table_regions import HERO_NAME_ROI
    x1, y1, x2, y2 = HERO_NAME_ROI
    crop = mesa[y1:y2, x1:x2]
    if crop.size == 0:
        return "Hero"
    result, _ = ocr(crop)
    if not result:
        return "Hero"
    for _, text, _ in result:
        t = text.strip()
        if t and len(t) >= 2 and not _STACK_RE.match(t) and not _IGNORE.search(t):
            return t
    return "Hero"


# ── Atribuição de blinds ──────────────────────────────────────────────────────

def assign_blind_nicks(blinds: dict, players: list[dict]) -> dict:
    """
    Associa um nick diferente a cada papel de blind (sb/bb/str),
    escolhendo o jogador mais próximo do chip e garantindo que nenhum
    jogador receba dois papéis.
    """
    if not players:
        return {role: {**info, "nick": role.upper()}
                for role, info in blinds.items() if info}

    result = {}
    used: set[str] = set()
    for role in ("sb", "bb", "str"):
        info = blinds.get(role)
        if not info:
            continue
        bx, by = info.get("cx", 0), info.get("cy", 0)
        best, best_d = None, float("inf")
        for p in players:
            nick = p.get("nick", "")
            if nick in used:
                continue
            d = math.hypot(p.get("cx", 0) - bx, p.get("cy", 0) - by)
            if d < best_d:
                best_d, best = d, p
        nick = best.get("nick", role.upper()) if best else role.upper()
        used.add(nick)
        result[role] = {**info, "nick": nick}
    return result
