# Torneo delle strategie sugli ETF

## Pre-registrazione (2026-11-17, scritta prima di vedere i risultati)

**Domanda.** Esiste una strategia nota e documentata che, sugli stessi ETF
del paper trading, batta in modo solido la strategia attuale (core
bilanciato con vol target 8%)?

**Perché le regole prima.** Provando molte strategie, una che sembra ottima
sul passato si trova sempre per caso. Regole, parametri e criteri sono
fissati qui e non si cambiano dopo aver visto i numeri. I parametri sono
quelli "da manuale" della letteratura, non ottimizzati.

### Dati ed esecuzione (uguali per tutti)

- Universo: i 10 ETF del core (SPY QQQ IWM EFA EEM IEF LQD TLT GLD VNQ),
  chiusure aggiustate Alpaca, `data/raw/bars_etf.csv` (2016 → 2026).
- Decisioni **una volta al mese**, sull'ultima chiusura del mese, con i soli
  dati disponibili fino a quel giorno.
- I nuovi pesi entrano in vigore alla chiusura del giorno di borsa
  successivo (ritardo di un giorno); tra un ribilanciamento e l'altro i pesi
  derivano con i prezzi.
- Costi: 10 punti base per lato sul controvalore scambiato.
- Liquidità: rendimento 0% (prudente). Sensibilità: liquidità al 2% annuo.
- Periodo di valutazione comune: dal primo giorno in cui tutte le strategie
  hanno 12 mesi di storia (inizio 2017) alla fine dei dati.
- Long-only, nessuna leva, somma dei pesi ≤ 100%.

### Riferimento

**R. Attuale** — pesi del core (azioni 60%, obbligazioni 30%, reali 10%)
scalati dal vol target 8% (volatilità del core a 63 giorni, esposizione
massima 100%). Nel torneo è ribilanciato mensilmente (il paper trading
usa bande giornaliere).

### Candidati (8 prove)

| | Strategia | Regola (parametri fissi) | Fonte |
|---|---|---|---|
| C1 | Core al 100% | pesi del core, senza vol target | portafoglio di policy |
| C2 | Pesi uguali (1/N) | 10% per ETF | DeMiguel, Garlappi, Uppal (2009) |
| C3 | Momentum assoluto 12 mesi | ogni ETF al peso del core se il rendimento a 12 mesi > 0, altrimenti liquidità | Moskowitz, Ooi, Pedersen (2012) |
| C4 | Media mobile 10 mesi | ogni ETF al peso del core se la chiusura mensile > media delle ultime 10 chiusure mensili, altrimenti liquidità | Faber (2007) |
| C5 | Momentum relativo top 3 | i 3 ETF con il miglior rendimento a 12 mesi, 1/3 ciascuno | Jegadeesh, Titman (1993); Faber (2010) |
| C6 | Dual momentum | se SPY a 12 mesi > 0: il migliore tra SPY ed EFA a 12 mesi, al 100%; altrimenti IEF al 100% | Antonacci (2014) |
| C7 | Inverso della volatilità | pesi ∝ 1 / volatilità a 63 giorni | risk parity "naïve" |
| C8 | Portafoglio permanente | SPY 25%, TLT 25%, GLD 25%, liquidità 25% | Browne (1987) |

### Criteri (decisi ora)

Un candidato **batte il riferimento** solo se soddisfa **tutti** i punti:

1. **Sharpe più alto** del riferimento sull'intero periodo, con p ≤ 0,05/8
   (correzione di Bonferroni per 8 prove) in un bootstrap a blocchi di 21
   giorni (5.000 ricampionamenti) sui rendimenti giornalieri appaiati.
2. Sharpe più alto del riferimento in **almeno 2 dei 3 sottoperiodi**
   (2017–2019, 2020–2022, 2023–2026).
3. **Drawdown massimo non peggiore** del riferimento.
4. Compatibile con i limiti dell'IPS (peso massimo 20% per posizione) oppure
   adattabile senza cambiare la regola.

Un candidato è **promettente** se soddisfa 2 e 3 e ha Sharpe più alto
sull'intero periodo ma non supera la soglia statistica 1: può entrare in
paper trading **in parallelo** (con capitale virtuale separato) per la
verifica in avanti, che è il test vero. Tutti gli altri sono scartati.

Si riporta anche il Deflated Sharpe Ratio con 9 prove (riferimento + 8).

---

## Risultati (2026-11-17, dopo la pre-registrazione)

Periodo: 2017-02-01 → 2026-11-06 (9 anni e 9 mesi). Comando:
`project-alpha strategy-lab` (report in `reports/lab/etf_torneo_v1/`,
sensibilità con liquidità al 2% in `reports/lab/etf_torneo_v1_cash2/`).

| Strategia | Rend. annuo | Volatilità | Sharpe | Max DD | Sottoperiodi vinti | p | Esito |
|---|---|---|---|---|---|---|---|
| R. Attuale (vol target 8%) | 5,7% | 9,1% | 0,66 | −20,2% | — | — | riferimento |
| C1 Core al 100% | 9,0% | 12,0% | 0,77 | −25,2% | 3/3 | 0,15 | scartata (drawdown) |
| C2 Pesi uguali | 8,5% | 11,7% | 0,76 | −25,8% | 3/3 | 0,23 | scartata (drawdown) |
| C3 Momentum assoluto 12m | 6,3% | 9,1% | 0,71 | −18,5% | 1/3 | 0,36 | scartata |
| C4 Media mobile 10 mesi | 6,1% | 7,7% | 0,81 | −14,0% | 1/3 | 0,27 | scartata |
| C5 Momentum relativo top 3 | 8,8% | 15,2% | 0,63 | −31,2% | 2/3 | 0,59 | scartata |
| C6 Dual momentum | 8,3% | 16,6% | 0,56 | −33,8% | 1/3 | 0,73 | scartata |
| C7 Inverso della volatilità | 6,4% | 9,2% | 0,72 | −24,3% | 3/3 | 0,36 | scartata (drawdown) |
| **C8 Portafoglio permanente** | 6,9% | 7,6% | **0,92** | −17,7% | **3/3** | 0,17 | **promettente** |

Soglia statistica: p ≤ 0,00625 (0,05/8). Con la liquidità al 2% le
conclusioni non cambiano (C8 Sharpe 0,98, p 0,15; tutti gli altri esiti
uguali).

### Lettura

1. **Nessuna strategia batte il riferimento in modo statisticamente
   solido.** Con meno di 10 anni di dati, differenze di Sharpe di questa
   ampiezza non si distinguono dal caso.
2. **Le strategie di timing e rotazione più famose non aiutano su questi
   ETF:** momentum relativo e dual momentum hanno rendimenti simili ma
   rischio e cadute molto maggiori (fino a −34%); momentum assoluto e media
   mobile riducono le cadute ma vincono in un solo sottoperiodo su tre.
3. **C8, portafoglio permanente** (azioni USA, Treasury lunghi, oro e
   liquidità, 25% ciascuno), è l'unico **promettente**: Sharpe più alto in
   tutti e tre i sottoperiodi e cadute minori del riferimento.
   Non compatibile così com'è con l'IPS: peso del 25% per posizione contro
   il limite del 20% (criterio 4), e la caduta massima storica (−17,7%)
   supera il limite del 15%, gestito però dallo stop a −12%.
4. **Il vol target attuale costa rendimento:** il core al 100% ha Sharpe più
   alto del riferimento in tutti i sottoperiodi; il vol target serve solo a
   ridurre le cadute (−20% contro −25%), coerente con la Fase 1.

### Decisioni proposte (al proprietario)

- **Nessun cambio al portafoglio in paper trading** sulla base del passato.
- **C8 in paper trading in parallelo**, con capitale virtuale separato, per
  la verifica in avanti; per rispettare l'IPS serve una decisione esplicita
  (eccezione al limite del 20% per C8, oppure non avviarlo).
- Nuove idee = nuove prove registrate qui, con la stessa procedura.

### Decisione del proprietario (2026-11-17)

- C8 in paper trading **in parallelo** dal 2026-11-17, con eccezione al
  limite del 25% per posizione: `configs/paper_permanente_v1.toml`, conto
  interno separato (ordini eseguiti all'apertura della seduta successiva,
  5 punti base di costo), stesse soglie di rischio del core.
- Il core attuale resta invariato.

---

# Torneo 2: decisione il 20 del mese sugli ultimi 20 giorni

## Pre-registrazione (2026-11-17, prima dei risultati)

**Idea del proprietario.** Ogni 20 del mese, in base all'andamento degli
ultimi 20 giorni di borsa, capire che direzione prenderà il mercato e
posizionarsi di conseguenza fino al mese successivo.

**Regole comuni:** come il primo torneo (stessi 10 ETF, stessi dati,
ritardo di un giorno, deriva dei pesi, 10 punti base per lato, liquidità
0%), con una sola differenza: la decisione si prende **all'ultima chiusura
disponibile al giorno 20 di ogni mese** (se il 20 è festivo o nel fine
settimana, l'ultima seduta prima). Rendimento a 20 giorni = chiusura del
giorno della decisione / chiusura di 20 sedute prima − 1.

**Candidati (4 prove, parametri fissi):**

| | Strategia | Regola |
|---|---|---|
| D1 | Direzione 20 giorni (segue il trend) | ogni ETF al peso del core se il rendimento a 20 giorni > 0, altrimenti liquidità |
| D2 | Inversione 20 giorni (compra i ribassi) | ogni ETF al peso del core se il rendimento a 20 giorni < 0, altrimenti liquidità |
| D3 | I 3 migliori a 20 giorni | i 3 ETF con il rendimento a 20 giorni più alto, 1/3 ciascuno |
| D4 | I 3 peggiori a 20 giorni | i 3 ETF con il rendimento a 20 giorni più basso, 1/3 ciascuno |

**Riferimento:** la strategia attuale (core con vol target 8%), simulata con
le stesse date di decisione.

**Criteri:** gli stessi del primo torneo, con la correzione per **12 prove
complessive** sugli stessi dati (8 del primo torneo + 4): soglia p ≤
0,05/12 ≈ 0,0042; almeno 2 sottoperiodi su 3; drawdown non peggiore del
riferimento. Deflated Sharpe con 13 serie (riferimento + 12 prove).

## Risultati del torneo 2 (2026-11-17)

Periodo: 2017-01-23 → 2026-11-06. Report: `reports/lab/etf_torneo_v2_20giorni/`
(`project-alpha strategy-lab --tournament 2`).

| Strategia | Rend. annuo | Volatilità | Sharpe | Max DD | Operazioni (turnover/anno) | Sottoperiodi vinti | p | Esito |
|---|---|---|---|---|---|---|---|---|
| R. Attuale (decisione il 20) | 4,7% | 9,1% | 0,56 | −21,9% | 1,0 | — | — | riferimento |
| D1 Direzione 20 giorni | 4,8% | 7,7% | 0,65 | −14,5% | 5,6 | 2/3 | 0,35 | promettente (per i criteri) |
| D2 Inversione 20 giorni | 3,2% | 7,8% | 0,44 | −19,3% | 5,5 | 2/3 | 0,68 | scartata |
| D3 I 3 migliori a 20 giorni | 8,6% | 14,4% | 0,65 | −28,5% | 15,9 | 1/3 | 0,38 | scartata |
| D4 I 3 peggiori a 20 giorni | 3,2% | 16,6% | 0,28 | −35,6% | 17,0 | 1/3 | 0,93 | scartata |

Soglia statistica: p ≤ 0,0042 (12 prove). Nessuna strategia la supera.

### Lettura

1. **Gli ultimi 20 giorni non dicono in modo affidabile dove va il mercato
   nel mese dopo.** Seguire la direzione (D1) rende quanto il riferimento
   (4,8% contro 4,7%) con meno oscillazioni; fare il contrario (D2, D4) va
   peggio; puntare sui 3 più forti (D3) rende di più ma con cadute fino al
   −28% e quasi 16 volte il portafoglio scambiato ogni anno.
2. **D1 è "promettente" solo per i criteri formali**, e non lo raccomando
   per il paper trading:
   - il riferimento stesso cambia molto con la sola data di
     ribilanciamento (Sharpe 0,56 decidendo il 20, 0,66 decidendo a fine
     mese): differenze di questa ampiezza sono rumore;
   - rispetto ai candidati del primo torneo D1 non è migliore (portafoglio
     permanente 0,92, media mobile 10 mesi 0,81);
   - scambia il portafoglio 5–6 volte l'anno: con soldi veri ogni vendita
     in guadagno paga il 26% e le perdite sugli ETF non compensano.
3. Conclusione: **niente cambia** nel paper trading; resta in prova il
   portafoglio permanente.

---

# Torneo 3: seguire la tendenza sulle candele settimanali

## Pre-registrazione (2026-12-01, prima dei risultati)

**Idea del proprietario.** Lavorare con le candele, ma lente: candele
settimanali, dove rumore e costi pesano meno, per seguire la tendenza di
asset diversi (azioni, obbligazioni, oro, immobiliare).

**Onestà sul contesto.** Il torneo 1 ha già provato la tendenza con
decisione **mensile** (C3 momentum 12 mesi, C4 media mobile 10 mesi):
cadute minori ma nessun vantaggio solido. Questo torneo prova la stessa
famiglia di regole con decisione **settimanale**: le prove contano tutte
insieme (8 + 4 + 4 = **16 prove** sugli stessi dati).

**Regole comuni:** come il torneo 1 (stessi 10 ETF e dati, ritardo di un
giorno, deriva dei pesi, 10 punti base per lato, liquidità 0%), con la
decisione presa **all'ultima chiusura di ogni settimana** sulla serie delle
chiusure settimanali. Ogni ETF "in tendenza" pesa quanto nel core; gli ETF
fuori tendenza vanno in liquidità. Riferimento: R (core con vol target 8%).
Periodo di valutazione: lo stesso del torneo 1 (da febbraio 2017).

| | Strategia | Regola sulle candele settimanali (parametri fissi, "da manuale") | Fonte |
|---|---|---|---|
| W1 | Media mobile 40 settimane | chiusura settimanale > media delle ultime 40 chiusure settimanali | Faber (2007), versione settimanale |
| W2 | Momentum 52 settimane | rendimento delle ultime 52 settimane > 0 | Moskowitz, Ooi, Pedersen (2012) |
| W3 | Incrocio delle medie 10/40 | media delle ultime 10 chiusure settimanali > media delle ultime 40 | regola classica dei trend follower |
| W4 | Rottura dei canali (Donchian) | entra quando la chiusura supera il massimo delle 20 settimane precedenti, esce quando scende sotto il minimo delle 10 settimane precedenti | regola delle "tartarughe" (Dennis, 1983), su candele settimanali |

**Criteri:** gli stessi del torneo 1, con Bonferroni su **16 prove**
(p ≤ 0,05/16 ≈ 0,0031). Una regola **promettente** (criteri 2 e 3 senza
soglia statistica) può entrare in paper trading in parallelo solo con una
decisione del proprietario. Si riportano anche il confronto con il core al
100% (C1) e la quota di tempo in liquidità.

## Risultati del torneo 3 (2026-12-01)

Comando: `project-alpha strategy-lab --tournament 3 --output reports/lab/etf_torneo_v3_settimanale`.
Nota d'implementazione: i dati del laboratorio sono chiusure, quindi in W4
"massimo" e "minimo" sono la chiusura settimanale più alta e più bassa.

| Strategia | Rend. annuo | Volatilità | Sharpe | Max DD | In liquidità | Sottoperiodi vinti | p | Esito |
|---|---|---|---|---|---|---|---|---|
| R. Attuale (decisione settimanale) | 5,1% | 8,5% | 0,63 | −17,5% | 21% | — | — | riferimento |
| **W1 Media mobile 40 settimane** | **6,7%** | 7,5% | **0,90** | **−8,6%** | 29% | 1/3 | 0,08 | scartata |
| W2 Momentum 52 settimane | 5,6% | 8,6% | 0,68 | −16,8% | 29% | 1/3 | 0,35 | scartata |
| W3 Incrocio 10/40 settimane | 5,8% | 9,3% | 0,65 | −22,6% | 29% | 2/3 | 0,40 | scartata (drawdown) |
| W4 Donchian 20/10 settimane | 4,2% | 6,1% | 0,70 | −7,5% | 45% | 1/3 | 0,39 | scartata |

Soglia statistica: p ≤ 0,0031 (16 prove).

### Lettura

1. **Nessuna regola passa i criteri.** Le differenze di Sharpe restano nel
   campo del caso con 10 anni di dati e 16 prove.
2. **W1, la media mobile di 40 settimane, è il risultato più interessante
   di tutti i tornei**: più rendimento (6,7% contro 5,1%) e **caduta massima
   dimezzata** (−8,6% contro −17,5%). Ma il vantaggio viene quasi tutto dal
   2020–2022, quando ha evitato il crollo congiunto di azioni e
   obbligazioni del 2022; negli altri due sottoperiodi fa leggermente
   peggio. Per le regole registrate è scartata (vince 1 sottoperiodo su 3,
   p 0,08): non entra in paper trading.
3. **Uso informativo.** La media di 40 settimane (circa 200 giorni di borsa)
   è la stessa linea che usa il portafoglio bitcoin: la mostriamo nella
   schermata delle candele, per ogni strumento, come indicazione di
   tendenza. Il sistema non la usa per decidere.

Prove complessive sugli ETF: 16. Prove totali del progetto: 35.
