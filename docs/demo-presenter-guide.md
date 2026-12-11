# Guida alla demo ANAC

Quattro percorsi per presentare **Appalti ANAC** e **Analisi ANAC**. Le citazioni sono prompt da copiare, uno alla volta. Dopo ogni invio, chiudi il riquadro dell’assistente per mostrare il risultato nella pagina.

Prima della presentazione, apri la demo in una nuova sessione e prova un prompt per scheda. Sul server deve essere configurata la chiave OpenAI. Per il percorso sulle descrizioni simili, verifica che l’export 2024–2026 e il file degli embedding distribuito con il progetto siano entrambi presenti. Se durante la demo l’assistente è indisponibile, puoi comunque mostrare rete, mappa delle spese, filtri, tabelle e approfondimenti predefiniti.

## Appalti ANAC

Apri **Assistente ANAC**, incolla ogni prompt in **Chiedi all’assistente ANAC** e premi **Aggiorna vista**.

### 1. Dalla rete agli appalti di una categoria

1. Nei **Filtri appalti ANAC**, imposta **Anno di pubblicazione** su **2025**. In **Appalti in cifre** indica il numero di lotti, il loro valore pubblicato e gli importi di aggiudicazione disponibili. Cambia **Valore delle categorie** per mostrare come si aggiornano le dimensioni delle bolle e la mappa. Torna a **Valore dei lotti**. La dimensione delle bolle degli aggiudicatari rappresenta il numero di lotti collegati.
2. Nella rete, trascina per cambiare prospettiva, usa la rotella per lo zoom e **Ripristina vista** per tornare all’inquadratura iniziale. Premi **Riproduci**, poi ferma la riproduzione e riporta il cursore su **Tutti i periodi**. Mostra il trimestre e la copertura sotto la rete. I totali e le tabelle continuano a seguire la barra laterale.
3. Aggiungi i centri e semplifica i collegamenti con due richieste successive.

   > Aggiungi i centri di costo alla rete degli appalti.

   > Nascondi i collegamenti diretti tra centri di costo e aggiudicatari.

4. Evidenzia la categoria nel contesto della rete, poi restringi la rete alla stessa categoria. Mostra la differenza tra le diciture **In evidenza** e **Filtro della rete** e verifica che **Appalti in cifre** continui a mostrare il totale del 2025.

   > Evidenzia la categoria Cultura e sport nella rete.

   > Ora filtra la rete sulla categoria Cultura e sport.

5. Clicca la bolla **Cultura e sport**. Mostra il dettaglio trimestrale e apri **Dati della selezione** per vedere i CIG. Indica il **Commento AI** generato dalla selezione, poi chiedi di modificare il grafico sotto la bolla.

   > Nel dettaglio della bolla selezionata, sovrapponi il numero dei lotti come barre e il valore dei lotti in euro come linea, con due assi separati, dal T1 al T4 2025.

6. Scorri a **Mappa delle spese**, seleziona **Cultura e sport** e mostra la **Composizione delle spese** per centro di costo. Passa a **Raggruppa per → Centro di costo** e scegli un riquadro per vedere la composizione per CPV. Chiudi mostrando **Aggiudicatari per categoria** e **Dettaglio dei lotti**. Per preparare il percorso successivo, usa **Ripristina dashboard ANAC** nel riquadro dell’assistente e mantieni il 2025 nella barra laterale.

### 2. Costruire e modificare una vista in diretta

1. Parti dalla rete ripristinata e crea un grafico sotto di essa. Il centro viene scelto in base al valore totale dei lotti del 2025 e rimane lo stesso in tutti i trimestri. Mostra il nome nel grafico e il centro evidenziato nella rete.

   > Sotto la rete, mostra con una linea il valore dei lotti per trimestre del centro di costo con il valore totale dei lotti più alto nel 2025.

2. Modifica lo stesso grafico in due turni. Il primo prompt usa il nome del centro mostrato nel grafico con l’export distribuito. Se l’export è cambiato, copia il nome che compare nel tuo grafico. Fai vedere gli assi per lotti ed euro, poi i valori nella tabella.

   > Aggiorna il grafico sotto la rete per DIREZIONE DI AREA INFRASTRUTTURE OO.PP. - STRADE. Per ogni trimestre del 2025 sovrapponi il numero dei lotti in barre e il valore dei lotti in euro come linea, con due assi separati.

   > Mostra le stesse due misure come tabella, mantenendo lo stesso centro e gli stessi trimestri.

3. Sostituisci la rete con un confronto che usa un anno diverso. Mostra l’etichetta del periodo nel grafico e il 2025 ancora selezionato nella barra laterale. Ripristina poi la rete con il secondo prompt.

   > Sostituisci la rete con un grafico a barre degli importi di aggiudicazione disponibili per trimestre di pubblicazione nel 2024.

   > Ripristina la rete degli appalti, usando il valore delle categorie impostato nella barra laterale.

4. Carica un approfondimento con controlli propri. Scegli una coppia in **Capofila / membro**, confronta i lotti vinti insieme con il numero di procedure distinte e indica i CIG nella tabella. Prova **Centri di costo da evidenziare** o **Aggiudicatari da evidenziare** per riportare un elemento nella rete.

   > Sotto la rete, mostrami le prime dieci coppie capofila–membro per numero di procedure distinte vinte insieme nel 2025.

5. Apri **Consumi e costi dell’assistente** nel riquadro dell’assistente e mostra richieste, token e stima in USD. Usa **Ripristina dashboard ANAC** per chiudere il percorso.

Se hai tempo, prova queste richieste una alla volta. Ogni richiesta riusa lo spazio sotto la rete.

| Vista da mostrare | Prompt da copiare | Azione da fare nella vista |
| --- | --- | --- |
| Coordinamento | Mostra sotto la rete Dove coordinare gli acquisti. | Scegli un CPV e clicca una barra per leggere i lotti del trimestre. |
| Confronto tra procedure | Mostra sotto la rete il confronto tra la gara multilotto più grande e le gare a lotto unico con lo stesso numero di lotti. | Scegli un centro e apri le tabelle di verifica. |
| Totali per struttura | Mostra sotto la rete il valore cumulativo delle procedure multilotto e a lotto singolo per DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA nel 2025. | Leggi il valore per gruppo nel grafico. |
| Frequenza trimestrale | Mostra sotto la rete la frequenza trimestrale di procedure e lotti. | Passa il puntatore sulle due barre di un trimestre per leggere i conteggi. |
| Frequenza per centro | Mostra sotto la rete la mappa di calore della frequenza acquisti per centro di costo e trimestre. | Clicca una cella con attività per evidenziare il centro nella rete. |
| Confronto fornitori | Apri Confronto fornitori sotto la rete. | Clicca una cella della mappa di calore, poi una riga di **Casi per centro di costo** per vedere lotti e aggiudicatari. |
| SmartCIG | Mostra l’archivio SmartCIG 2023 sotto la rete. | Cerca `manutenzione` in **Cerca nell’oggetto del lotto**. |
| Pilota | Mostra il dettaglio pilota degli acquisti sotto la rete. | In **Filtri del pilota** scegli una famiglia, poi apri **Rete di famiglie e fornitori** e clicca una bolla per vedere i CIG collegati. |

Per mostrare che puoi aggiungere un grafico indipendente, usa questo prompt e scorri sotto la rete e gli eventuali approfondimenti.

> Aggiungi un nuovo grafico a barre con i primi cinque centri di costo per valore dei lotti nel 2025. Mantieni i grafici già presenti.

## Analisi ANAC

Qui l’assistente risponde sui dati e può mostrare un solo dettaglio sotto ciascun grafico principale. Una nuova richiesta di dettaglio per lo stesso grafico sostituisce il dettaglio precedente. Apri **Assistente ANAC**, incolla ogni prompt in **Chiedi dei lotti** e premi **Invia domanda**.

### 1. Dal perimetro di spesa ai numeri dietro un grafico

1. Usa **Ripristina vista** accanto ad **Analizza**. In **Anni di pubblicazione** lascia **2024** e **2025**. Nella **Mappa delle spese**, scegli **Sanità e assistenza sociale**. Passa a **Raggruppa per → Centro di costo** e seleziona **DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA** dalla mappa o dal menu. Indica i due filtri, poi premi **Analizza** per ottenere una prima esplorazione senza scrivere un prompt. Apri **Verifica i lotti** sotto un risultato.
2. Chiedi una serie precisa per rendere ripetibile la parte successiva. Rimani nello stesso perimetro.

   > Nel perimetro selezionato, crea un solo grafico a linee con il numero di lotti distinti per trimestre di pubblicazione.

3. Clicca un punto della linea oppure trascina un intervallo. Mostra il riepilogo, **Dati della selezione** e **Commento AI**. Premi **Usa selezione in chat** e invia la richiesta seguente. Mostra come la chat usa i lotti dei trimestri selezionati.

   > Per i trimestri selezionati, quali tipi di procedura contano più lotti? Indica il conteggio dei lotti distinti per tipo di procedura.

4. Nel riquadro dell’assistente premi **Rimuovi selezione**. Invia i tre prompt uno alla volta. Dopo il secondo, mostra la tabella e la dicitura **Grafico di origine**. Dopo il terzo, mostra il grafico a linee originale con le barre al posto della tabella.

   > Nel grafico trimestrale dei lotti, qual è il trimestre con più lotti? Indica il numero esatto.

   > Aggiungi una tabella sotto il grafico trimestrale, con gli stessi trimestri e conteggi.

   > Sostituisci la tabella di dettaglio con un grafico a barre che mostri gli stessi trimestri e conteggi. Mantieni il grafico a linee originale.

5. Cancella i filtri con **Ripristina vista**, lasciando di nuovo solo il 2024 e il 2025. In **Approfondimenti sugli acquisti**, scegli il CPV `79952000-2` in **Dove coordinare gli acquisti** e clicca una barra per aprire i lotti del trimestre. In **Quante procedure gestire**, seleziona **DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA** e apri entrambe le tabelle di verifica. Con l’export distribuito, il confronto mostra 11 lotti per gruppo, in una gara da un lato e in 11 gare dall’altro. Apri infine **Approfondimento: fornitori che vincono insieme** e **Fonti e conteggi**.

### 2. Verificare due lotti simili fino ai CIG

1. Riparti da **Ripristina vista**. Lascia **2024** e **2025** e scegli **Sanità e assistenza sociale** come **Categoria CPV**. Lascia **Centro di costo** su **Tutti**, così la ricerca può confrontare centri diversi.
2. Chiedi un grafico a dispersione. Passa il puntatore su un punto, poi apri **Verifica le coppie più simili** per mostrare i due CIG, le date, i centri e gli oggetti dei lotti.

   > Cerca coppie di lotti aggiudicati con descrizioni simili tra centri di costo diversi. Mostra un solo grafico a dispersione, con i giorni tra le pubblicazioni sull’asse X e la similarità coseno sull’asse Y.

3. Clicca un punto, apri **Dati della selezione** e premi **Usa selezione in chat**. Chiedi una verifica puntuale e confronta la risposta con le righe della selezione.

   > Per la coppia selezionata, consulta i due lotti e riportami CIG, oggetto, centro di costo e data di pubblicazione di ciascuno. Quale elemento concreto dei due oggetti suggerisce di confrontare i capitolati?

4. Premi **Rimuovi selezione** e aggiungi il dettaglio sulle date di aggiudicazione. Mostra il grafico principale con le date di pubblicazione e, subito sotto, il dettaglio con il nuovo asse e il conteggio delle coppie con entrambe le date. Le corrispondenze tra descrizioni servono a scegliere quali capitolati verificare prima di valutare un acquisto congiunto.

   > Sotto il grafico delle coppie simili, aggiungi una vista delle stesse coppie con i giorni tra le aggiudicazioni sull’asse X e la similarità coseno sull’asse Y. Usa le coppie che hanno entrambe le date di aggiudicazione.

5. Mostra lo storico della chat e **Consumi e costi dell’assistente**. Cambia un filtro per far vedere come la chat segnala il nuovo perimetro e come la pagina rimuove i grafici del perimetro precedente.

Come confronto aggiuntivo, ripristina la vista e lascia il 2024 e il 2025 prima di inviare questo prompt.

> Mostra in tabella il numero di affidamenti diretti aggiudicati per trimestre di pubblicazione nel 2024 e nel 2025. Confronta gli stessi trimestri nei due anni.
