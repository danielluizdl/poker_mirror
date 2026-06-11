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

## Comandos

```bash
# Capturar templates visuais (primeira vez)
python tools/capture_templates.py video.mp4

# Testar detecção num frame
python main.py --scan frame.png

# Processar vídeo completo
python main.py video.mp4
```

## Estrutura

```
capture/        — extração de frames do vídeo
vision/         — template matching + OCR
engine/         — máquina de estados de mãos
output/         — escrita de hand history
tools/          — ferramentas de calibração
templates/      — imagens de referência (PNGs capturados pelo usuário)
```
