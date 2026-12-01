# Laboratorio: GainzAlgo V2 Alpha e l'effetto di inizio mese

## Pre-registrazione (2026-12-01, scritta prima di calcolare qualsiasi risultato)

**Domanda del proprietario.** GainzAlgo V2 Alpha è un indicatore venduto a
~300 $ che promette segnali BUY/SELL con tassi di vincita "spesso oltre il
75%". Funziona davvero? C'è qualcosa da integrare?

Regole e criteri sono fissati qui e non si cambiano dopo aver visto i
numeri. Una variante è una nuova prova, da registrare.

### Le regole dell'indicatore (versione a codice aperto su TradingView)

Fonte: script "GainzAlgo V2 [Alpha]" pubblicato come open source su
TradingView (non sappiamo quanto sia fedele alla versione a pagamento).
Parametri fissi dello script: stabilità della candela 0,7, soglia RSI 80,
confronto con 10 candele prima, RSI(14), ATR(14).

- **Candela stabile**: |chiusura − apertura| / true range > 0,7.
- **BUY**: engulfing rialzista (candela precedente rossa, attuale verde,
  chiusura sopra l'apertura precedente) **e** candela stabile **e**
  RSI < 80 **e** chiusura sotto quella di 10 candele prima.
- **SELL**: engulfing ribassista (precedente verde, attuale rossa, chiusura
  sotto l'apertura precedente) **e** candela stabile **e** RSI > 20 **e**
  chiusura sopra quella di 10 candele prima.
- **Niente segnali ripetuti**: un BUY dopo un BUY (o SELL dopo SELL) è
  ignorato, come nell'impostazione predefinita.
- **Stop** a 1 × ATR(14) dal prezzo; **obiettivo** a 1×, 1,5×, 2× o 4×
  la distanza dello stop (rapporti 1:1, 2:3, 1:2, 1:4 dello script).

### Esecuzione simulata

- Segnale alla **chiusura** della candela; **entrata all'apertura della
  candela successiva** (si può agire solo dopo la chiusura). Stop e
  obiettivo si calcolano dall'ATR del segnale e si applicano al prezzo
  d'entrata.
- Uscita al primo tra obiettivo e stop toccati da massimo/minimo delle
  candele successive (dalla candela d'entrata in poi). Se nella stessa
  candela sono toccati **entrambi**, si conta lo **stop** (ipotesi
  prudente). Se l'apertura salta oltre un livello, si esce all'apertura.
  Senza uscita entro **50 candele** si chiude alla chiusura della 50ª.
- Long per BUY, short per SELL; una posizione alla volta per simbolo
  (i segnali durante una posizione aperta sono ignorati).
- **Costi per lato**: 5 punti base sui dati giornalieri, 1 punto base sulle
  candele da 15 minuti. Sensibilità: costi doppi.

### Dati (3 insiemi × 4 rapporti = 12 prove)

| | Dati | Periodo |
|---|---|---|
| G1 | ETF multi-asset giornalieri (`bars_etf.csv`, 11 ETF) | 2016 → 2026 |
| G2 | DEV15 giornalieri (`bars_dev15.csv`, 15 titoli) | 2018 → 2026 |
| G3 | Candele da 15 minuti di SPY e QQQ (`bars_intraday_15min.csv`), solo seduta regolare, nessuna posizione overnight (uscita forzata all'ultima candela del giorno) | 2020 → 2026; si esegue sul PC, dove ci sono i dati |

Il validation set resta chiuso.

### Misure

- Tasso di vincita (quota di operazioni con risultato netto > 0).
- **Risultato medio per operazione in R** (1 R = distanza dello stop) e in
  percentuale; fattore di profitto; numero di operazioni.
- **Confronto con entrate a caso** (la prova decisiva): 2.000 simulazioni
  con lo stesso numero di operazioni, stessi simboli, stessa direzione
  (long/short) e stesse regole di uscita, ma su candele scelte a caso.
  p-value = quota di simulazioni con risultato medio ≥ quello del segnale.

### Criteri (tutti necessari per "funziona")

1. Risultato medio netto per operazione > 0 con test t unilaterale
   **p ≤ 0,05/12 ≈ 0,0042**.
2. Batte le entrate a caso con **p ≤ 0,0042**.
3. Positivo anche con costi doppi.
4. Almeno 30 operazioni.

Il tasso di vincita da solo **non** è un criterio: con obiettivo vicino e
stop lontano si vince spesso e si perde comunque.

### Curiosità: l'effetto di inizio mese (T1, 1 prova)

Effetto documentato negli studi da decenni: gran parte del rendimento delle
azioni arriva intorno al cambio del mese.

- **Regola**: SPY investito dalla chiusura del **penultimo** giorno di borsa
  del mese alla chiusura del **3°** giorno di borsa del mese successivo
  (cioè l'ultimo giorno e i primi 3), altrimenti liquidità (rendimento 0).
- Dati: SPY da `bars_dev15.csv` (2018 → 2026). Costi 5 punti base per lato.
- Misure: rendimento annuo, Sharpe, quota di tempo investito, confronto con
  SPY sempre investito alla stessa esposizione media (stesso rischio).
- **Criterio**: Sharpe superiore a quello di SPY sempre investito con
  bootstrap a blocchi (12 mesi, 2.000 campioni) **p ≤ 0,05**.

Prove totali di questo laboratorio: 13 (12 + 1).

---

## Risultati (2026-12-01)

File: `reports/lab/gainzalgo_v1/risultati_giornalieri.csv`,
`reports/lab/gainzalgo_v1/inizio_mese.json`. G3 (15 minuti) va eseguita sul
PC con `python -m project_alpha.gainz_lab`: le regole sono già fissate qui.

### GainzAlgo V2 Alpha, dati giornalieri: 8 prove su 8 scartate

| Dati | Rapporto | Operazioni | Vinte | Media per operazione | Entrate a caso | p contro il caso | Con costi doppi |
|---|---|---|---|---|---|---|---|
| ETF | 1:1 | 284 | 51,4% | −0,08 R | −0,11 R | 0,32 | −0,18 R |
| ETF | 2:3 | 282 | 44,7% | +0,01 R | −0,10 R | 0,09 | −0,10 R |
| ETF | 1:2 | 278 | 38,5% | +0,02 R | −0,10 R | 0,09 | −0,08 R |
| ETF | 1:4 | 259 | 24,3% | +0,04 R | −0,08 R | 0,17 | −0,07 R |
| DEV15 | 1:1 | 339 | 47,5% | −0,07 R | −0,05 R | 0,62 | −0,11 R |
| DEV15 | 2:3 | 337 | 41,3% | 0,00 R | −0,04 R | 0,27 | −0,05 R |
| DEV15 | 1:2 | 334 | 35,9% | +0,04 R | −0,05 R | 0,14 | −0,01 R |
| DEV15 | 1:4 | 313 | 21,7% | −0,04 R | −0,02 R | 0,56 | −0,08 R |

Lettura:

- **Il "75% di vincite" non c'è**: il massimo è 51% (rapporto 1:1), e con
  obiettivi più lontani scende come deve scendere (36–39% a 1:2, 22–24% a
  1:4).
- Il risultato medio per operazione è attorno a zero: tra −0,08 e +0,04
  volte il rischio. Nessuna prova supera il test (p ≤ 0,0042), nessuna batte
  in modo significativo le entrate a caso, e con costi doppi sono tutte
  negative.
- Sugli ETF il segnale fa un po' meglio delle entrate a caso (p 0,09), ma è
  il genere di differenza che con 12 prove capita per fortuna.

### Effetto di inizio mese su SPY (2018 → 2026): scartato

- Investito il 19% dei giorni, ha preso il 22% del rendimento di SPY: quasi
  esattamente la sua parte, cioè nessun effetto speciale in questo periodo.
- Sharpe 0,26 contro 0,82 di SPY sempre investito (p = 0,96).
- Coerente con gli studi più recenti: l'effetto documentato fino agli anni
  '90–2000 si è molto attenuato da quando è noto.

Prove totali registrate in questo laboratorio finora: 9 (8 + 1); G3 ne
aggiungerà 4.
