"""
Resolve o total REAL do pot de uma mão a partir da sequência de leituras
do display "Pote Total".

Problema (descoberto na validação com gabarito, ver
tests/fixtures/pot_reads.json): o display do WPT Global INCLUI a aposta em
andamento e NÃO desconta aposta não paga devolvida. Quando todos foldam
para a última aposta, o display fica no valor inflado até a mão fechar:

    ... 114 BB → [aposta 57,2] → 171 BB → fold → (display segue 171)
    Total real do hand history: 114 BB.

Numa mão que vai a showdown (ou termina sem aposta pendente), o último
valor exibido É o total real.

Heurística quando não se sabe se houve showdown: um fold para a última
aposta fecha a mão em poucos segundos — se o ÚLTIMO salto de valor viveu
pouco tempo até o fim da mão (dwell < threshold), ele era uma aposta que
ninguém pagou e o total real é o valor ANTERIOR. Um board que foi até o
fim com check/call fica parado no valor final por muito mais tempo.
Medido nas fixtures reais: apostas devolvidas viveram 8-9s; o valor final
de um showdown viveu 44s.
"""
from __future__ import annotations


def resolve_total_pot(
    reads: list[tuple[float, float]],
    *,
    showdown: bool | None = None,
    hand_end: float | None = None,
    dwell_threshold: float = 15.0,
) -> float | None:
    """
    reads:    [(tempo_ou_frame, valor_bb)] das leituras da mão, em ordem.
              Tempo na mesma unidade de hand_end e dwell_threshold.
    showdown: True  → o display final é o total real (aposta paga/checks);
              False → houve fold para aposta pendente, desconta o último salto;
              None  → decide pela heurística do tempo de vida do último salto.
    hand_end: instante em que a mão terminou (default: última leitura).
    Retorna o total em BB, ou None sem leituras válidas.
    """
    cleaned = _monotonic(reads)
    if not cleaned:
        return None

    # Segmentos de valor constante: [(valor, t_inicio)]
    segments: list[tuple[float, float]] = []
    for t, v in cleaned:
        if not segments or segments[-1][0] != v:
            segments.append((v, t))

    last_v, last_t = segments[-1]
    if len(segments) == 1:
        return last_v
    prev_v = segments[-2][0]

    if showdown is True:
        return last_v
    if showdown is False:
        return prev_v

    end = hand_end if hand_end is not None else cleaned[-1][0]
    end = max(end, cleaned[-1][0])   # mão truncada: usa a última leitura
    dwell = end - last_t
    if dwell < dwell_threshold:
        return prev_v        # salto recente sem resposta = aposta devolvida
    return last_v


def _monotonic(reads: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """
    Remove leituras que QUEBRAM a monotonicidade: o display só cresce
    dentro da mão, então um valor abaixo do máximo corrente é lixo de OCR
    (dígito derrubado: '47,1' lido como '7,1').
    """
    out: list[tuple[float, float]] = []
    running_max = float("-inf")
    for t, v in reads:
        if v is None:
            continue
        if v >= running_max:
            out.append((t, v))
            running_max = v
    return out
