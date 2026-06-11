"""
Define as regiões de cada mesa no frame completo (1920x1080, grid 2x2).

Cada TableRegion representa uma das 4 janelas do GGPoker na tela.
As coordenadas dos elementos encontrados pelo TemplateFinder são sempre
relativas à mesa — use to_global() para converter para coordenadas de tela.

Nota: as top tables (index 0 e 1) têm barra de título Windows visível com
o nome e stake da mesa. As bottom tables (index 2 e 3) usam janela borderless
e o título não é visível — usa-se fallback por posição.
"""
from dataclasses import dataclass
import re
import numpy as np

# Regex para extrair info do título: "HL3409 - 0.05/0.1/0.2(0.05) - NLHE"
_TITLE_RE = re.compile(
    r'(?P<name>\w+)\s*[-–]\s*'
    r'(?P<sb>[\d.]+)/(?P<bb>[\d.]+)/(?P<str>[\d.]+)'
    r'(?:\((?P<ante>[\d.]+)\))?'
    r'\s*[-–]\s*(?P<game>\w+)'
)

# Fallbacks para mesas sem título visível (bottom tables)
_FALLBACK_NAMES = {2: "TABLE_BL", 3: "TABLE_BR"}


@dataclass(frozen=True)
class TableRegion:
    index: int        # 0–3
    x: int            # offset x no frame global
    y: int            # offset y no frame global
    w: int = 960
    h: int = 540

    @property
    def name(self) -> str:
        return ["top_left", "top_right", "bottom_left", "bottom_right"][self.index]

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y:self.y + self.h, self.x:self.x + self.w]

    def to_global(self, x: int, y: int) -> tuple[int, int]:
        return (self.x + x, self.y + y)

    def read_title(self, frame: np.ndarray, ocr) -> dict:
        """
        Lê o título da janela e retorna dict com name, sb, bb, str, ante, game.
        Usa fallback por posição se o título não for legível (bottom tables).
        """
        mesa       = self.crop(frame)
        title_crop = mesa[0:22, 0:760]
        result, _  = ocr(title_crop)
        raw        = " ".join(r[1] for r in result) if result else ""
        m          = _TITLE_RE.search(raw)
        if m:
            return {
                "table_name": m.group("name"),
                "sb":         float(m.group("sb")),
                "bb":         float(m.group("bb")),
                "str":        float(m.group("str")),
                "ante":       float(m.group("ante")) if m.group("ante") else 0.0,
                "game":       m.group("game"),
            }
        # Fallback: bottom tables sem título visível
        return {
            "table_name": _FALLBACK_NAMES.get(self.index, f"TABLE_{self.index}"),
            "sb":   0.05, "bb": 0.10, "str": 0.20, "ante": 0.05,
            "game": "NLHE",
        }


# Regiões fixas para o layout 2x2 em 1920x1080
TABLES: list[TableRegion] = [
    TableRegion(index=0, x=0,    y=0),    # top_left
    TableRegion(index=1, x=960,  y=0),    # top_right
    TableRegion(index=2, x=0,    y=540),  # bottom_left
    TableRegion(index=3, x=960,  y=540),  # bottom_right
]


def table_at(x: int, y: int) -> TableRegion:
    """Retorna qual mesa contém o ponto (x, y) em coordenadas globais."""
    for t in TABLES:
        if t.x <= x < t.x + t.w and t.y <= y < t.y + t.h:
            return t
    raise ValueError(f"Ponto ({x}, {y}) fora das regiões conhecidas")


# ROIs fixas dentro de cada mesa (relativas ao canto superior esquerdo da mesa)
# Mapeadas visualmente a partir do video.mp4 (1920x1080, grid 2x2).
HERO_CARDS_ROI = (310, 390, 390, 470)   # (x1, y1, x2, y2) — área das 2 cartas do hero
HERO_NAME_ROI  = (300, 436, 620, 458)   # nome do hero
POT_VALUE_ROI  = (460, 158, 650, 182)   # valor numérico à direita do "Pote Total :"

# Anel onde fichas de aposta aparecem (ao lado de cada jogador, ao redor da
# mesa inteira — não só no centro). Usado como proxy de "houve ação" (mudança
# visual entre frames) na inferência de ações — ver
# engine/hand_tracker.py:_infer_actions.
# Calibrado visualmente contra video_cortado_1min.mp4: apostas observadas em
# y≈110 (topo), y≈210 (laterais) e y≈330-360 (baixo).
ACTION_RING_OUTER = (140, 90, 820, 380)    # (x1, y1, x2, y2) — área de apostas
# Zona excluída do anel: board + "Pote Total" — carta virando e pot mudando
# não são movimento de fichas de aposta.
ACTION_RING_HOLE  = (300, 150, 690, 270)
