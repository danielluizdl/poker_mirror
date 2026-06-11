# Poker Mirror

Rastreador de mãos de poker para GGPoker/WPT Global via análise de vídeo.

## Diferença fundamental do projeto anterior (Review_Game)

**Review_Game**: coordenadas fixas (ROIs) calibradas manualmente por mesa.
Problema: qualquer mudança de layout quebra tudo e exige recalibração.

**Poker Mirror**: template matching — o sistema aprende a APARÊNCIA visual
de cada elemento (botão dealer, rótulo "Pot:", área de cartas) e os encontra
automaticamente em qualquer posição da tela.

## Fluxo principal

```
video.mp4
  → capture/video_reader.py     (extrai frames com mudança relevante)
  → vision/template_finder.py   (localiza elementos por aparência visual)
  → vision/ocr_reader.py        (OCR nas regiões encontradas)
  → engine/hand_tracker.py      (monta mãos a partir da sequência de frames)
  → output/hh_writer.py         (gera hand history no formato PokerStars)
```

## Como calibrar (apenas uma vez)

```bash
python tools/capture_templates.py video.mp4
```

Abre o vídeo, você arrasta para selecionar cada elemento da lista e salva.
Os templates ficam em `templates/` como PNGs. Não é necessário recalibrar
a menos que o GGPoker mude o visual do cliente.

Templates necessários:
- `table_felt`    — pequena área do feltro verde (localiza as mesas)
- `pot_label`     — o texto/ícone "Pot:" (lê o valor à direita)
- `dealer_btn`    — o botão "D" do dealer (identifica o BTN)
- `sb_label`      — chip/texto de small blind
- `bb_label`      — chip/texto de big blind
- `hero_cards_bg` — fundo da área de cartas do hero

## Leitura de cartas (vision/card_reader.py)

- `templates/cards/` — 52 PNGs das cartas do board (origem: projeto
  Capturer_Hand, mesmo cliente WPT Global/Nexa). Board lido por template
  matching 1:1 (cartas reais pontuam 0.95+, ruído <0.40).
- Hole cards do hero são renderizadas menores (~70%) e inclinadas —
  template matching NÃO funciona nelas. São lidas por máscara de cor HSV
  (naipe) + classificação de forma do glifo branco do rank (referências
  extraídas dos próprios templates, varredura de rotação ±9°).
- Tudo 100% CPU — sem CNN/GPU por decisão de projeto (PC modesto).
- O tracker vota entre frames; o voto majoritário por slot elimina erros
  de frames de animação.

Cores dos naipes no WPT Global (HSV): ♣ verde (H 55-90), ♦ azul
(H 95-130), ♥ vermelho (H<15 ou >165), ♠ escuro (V<90).

## Comandos

```bash
# Capturar templates visuais (primeira vez)
python tools/capture_templates.py video.mp4

# Testar detecção num frame
python main.py --scan frame.png

# Processar vídeo completo
python main.py video.mp4

# Validar contra ground truth real (3 mãos verificadas à mão)
python tools/validate_gabarito.py ../Capturer_Hand/video_cortado_1min.mp4 ../Capturer_Hand/gabarito.txt
```

## Validação (estado em 2026-06-11)

Score contra gabarito real: **1.000 — board, hole cards, streets e pot
perfeitos nas 3 mãos verificadas**. O campo `winner` ainda não é extraído
(não pontuado).

O pot usa `engine/pot_resolver.py`: o display "Pote Total" inclui aposta
em andamento e não desconta aposta não paga devolvida; o resolver detecta
o padrão (último salto sem resposta + mão fechando logo depois) e
desconta. É heurística — a detecção de ações (próxima fase) dará o sinal
exato de showdown/fold.

Testes sem vídeo: `python -m pytest tests/` (pot resolver com fixtures
reais, round-trip writer→parser→scorer, boards sintéticos com os 52
templates).

## Próxima fase: ações por jogador + winner + showdown

Assets já no repo (origem: Capturer_Hand, mesmo cliente):
- `templates/actions/` — rótulos que aparecem ABAIXO de cada seat quando o
  jogador age: `desistir` (fold), `pagar` (call), `aumentar` (raise),
  `passar` (check), `Aposta` (bet), `allin`, `straddle`, `winner`,
  `mostrar_cartas`. Detectar por template matching (find_all) e associar
  ao seat mais próximo — mesma técnica do dealer_btn/blinds.
- `templates/cards_seats/left/` e `right/` — 52+52 cartas de showdown do
  vilão (carta esquerda e direita do combo têm renderização diferente).

Plano:
1. `vision/action_reader.py`: por frame, encontrar rótulos de ação +
   valor apostado ao lado (OCR "X BB") e mapear ao seat
2. Tracker acumula (seat, ação, valor, street) → HH com linhas de ação
3. `winner` no fim da mão (template winner + seat) — fecha o último campo
   do scorer
4. Showdown do vilão (cards_seats) → combos completos no HH
5. Com fold/showdown exatos, trocar a heurística do pot_resolver pelo
   sinal real (showdown=True/False)

Validar sempre: `python tools/validate_gabarito.py ...` (o gabarito tem as
ações reais de cada mão — o scorer pode ganhar um campo `actions`).

## Estrutura

```
capture/        — extração de frames do vídeo
vision/         — template matching + OCR
engine/         — máquina de estados de mãos
output/         — escrita de hand history
tools/          — ferramentas de calibração
templates/      — imagens de referência (PNGs capturados pelo usuário)
```
