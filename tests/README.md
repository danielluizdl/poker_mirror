# Validação por gabarito

O **gabarito** é a hand history REAL (ground truth) — exportada pelo cliente
GGPoker/WPT Global ou escrita à mão observando o vídeo. O scorer compara as
mãos extraídas por visão contra ela e mede a acurácia do reconhecimento.

## Como validar com vídeo + gabarito real (fluxo completo)

1. Coloque `video.mp4` na raiz do repo e o gabarito em `tests/gabarito.txt`
   (formato PokerStars/GG — o mesmo que `output/hh_writer.py` emite).
2. Rode o pipeline e pontue:

```python
from engine.gabarito_parser import parse_gabarito_file
from engine.scorer import score_all

hands  = run_pipeline("video.mp4")        # lista de engine.hand_tracker.Hand
gab    = parse_gabarito_file("tests/gabarito.txt")
report = score_all(hands, gab)
print(report.summary())
```

`score_all` pareia cada mão do gabarito com a Hand de visão mais parecida
(por board + hole + mesa) e pontua, por campo, `board`, `hole`, `streets`,
`winner` e `pot`. Campos que a visão ainda não extrai (ex.: `winner`) ou que
o gabarito não informa ficam marcados como não-medidos (`--`) e são excluídos
da média — o score reflete só o que foi de fato comparado.

## Self-test sem vídeo

Quando não há vídeo nem gabarito real disponível (ex.: container remoto),
`tools/test_scorer.py` exercita parser + scorer + matcher usando as 12 mãos
já geradas em `output/hand_history_slice.txt` como gabarito:

```bash
python tools/test_scorer.py
```

Espera-se auto-consistência 1.00 nos campos extraídos e detecção de uma
divergência injetada de propósito.
