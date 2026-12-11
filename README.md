# Appalti del Comune di Genova

An internal Italian-language dashboard for Genoa’s ANAC procurement records.

The [Italian presenter guide](docs/demo-presenter-guide.md) has two live walkthroughs per tab for **Appalti ANAC** and **Analisi ANAC**, with click instructions, copy-ready prompts, and what to show after each interaction.

The **Appalti ANAC** tab covers lots published in 2024–2026. Its network links each primary CPV category to its awardees. Category bubble area shows reported award amounts or lot values. Awardee bubble area shows the number of distinct lots won. Drag left or right to turn the network and up or down to tilt it. Scroll to zoom, hold Shift and drag to pan, or use **Rotazione (°)** to rotate in the plane of the screen. **Ripristina vista** restores the starting view. Click a bubble to keep its links and details visible. Click empty space or press Esc to clear the selection.

Use the quarterly slider or **Riproduci** to follow the network by the lot’s publication quarter. Positions, the camera, and the bubble-size scale stay fixed across quarters. The caption shows how many lots have a linked awardee or a reported award amount, and pinning a bubble reveals its quarterly trend. The starting view aggregates all periods within the sidebar filters. The time slider applies to the network. The totals and tables follow the sidebar filters.

Select a network bubble or a **Mappa delle spese** tile to see the lots in **Dati della selezione**. When the assistant is enabled, **Commento AI** highlights patterns in the selected lots within the active filters.

The awardee export joins to lots by CIG. The awardee table links suppliers to their categories and counts the distinct lots in each category. The lot table shows all linked awardees for each CIG. Monetary figures are counted once per lot because the source gives lot-level amounts.

**Analisi ANAC** uses the 2024–2025 exports to show where cost centres could review similar direct awards together. The value chart offers centres with enough single-lot procedures to match the lot count of their largest multi-lot procedure. It selects single-lot procedures by proximity to the multi-lot procedure’s first publication date. All lots in a procedure must belong to the selected centre. The supplier-team detail shows distinct procedures alongside lots won together.

At the top of **Analisi ANAC**, the spending treemap starts with the 2024–2026 export. Select a CPV category or cost centre and click **Analizza**, or ask a question in **Chiedi dei lotti**. Try `Quali centri hanno pubblicato più lotti nel 2025 per Informatica, ufficio e telecomunicazioni?` or `Confronta il numero di affidamenti diretti nel 2025 e nel 2026`. Use **Verifica i lotti** to inspect the records behind a finding. Similar descriptions published close together are candidates to review for coordination.

In **Appalti ANAC**, ask the assistant to show purchasing frequency, **SmartCIG 2023**, **Confronto fornitori**, or the purchasing pilot below the network. The frequency charts count procedures and lots by publication quarter from the 2023–2026 ordinary CIG exports and follow the sidebar filters. Search **SmartCIG 2023** by contract title to see counts by reporting quarter. The pilot ranks purchasing families by reported award value, compares their last two observed purchases, and links families and suppliers to CIGs in its network. Framework agreements are references and their call-offs count as purchase events.

The cost-centre heatmap shows distinct procedures by publication quarter. Hover over a cell for the procedure and lot counts. Click a cell to highlight its centre in the network. To view the ordinary CIG archive, choose 2023 in the **Appalti ANAC** sidebar.

**Confronto fornitori** compares awarded goods or services from 2024–2026. The heatmap shows the distinct suppliers across matching lots in each primary CPV and quarter. Click a cell to filter cases by that CPV and quarter, then select a case to review its lots and awardees. Each case contains at least two distinct lots with different awardees. Use the title match to find candidates and check the order lines or specifications to confirm equivalence.

## 2023 procurement data

The historical CSVs contain records for the Comune di Genova (tax code `00856930102`) from all 12 months of ANAC’s [ordinary CIG archive](https://www.dati.gov.it/node/view-dataset/dataset?id=64a3fcfd-bf5f-484d-96cd-a19804ae5bf0) and [SmartCIG archive](https://www.dati.gov.it/node/view-dataset/dataset?id=1db62cf5-7698-4d3d-903a-ed48d6d38e1d).

- [Ordinary CIG](datasets/ANAC_CIG_Comune_di_Genova_2023.csv) contains 1,004 distinct lots with a publication date and a primary CPV code. ANAC marks 690 lots as awarded. The file preserves the framework CIG where available and records the outcome reporting date in `data_comunicazione_esito`.
- [SmartCIG](datasets/ANAC_SmartCIG_Comune_di_Genova_2023.csv) contains 3,489 distinct records with a reporting date. The source supplies contract titles and types. CPV codes, award outcomes, and publication dates are unavailable in this archive.

Use the ordinary CIG data for publication counts by CPV. Use SmartCIG reporting dates and contract titles to find records for review.

## Run locally

Requires Python 3.12 or newer.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit. The dashboard opens on **Appalti ANAC**. The sidebar follows the selected tab and remembers its filters when you switch views.

## Enable the ANAC assistant

Set `OPENAI_API_KEY` in the server environment. The **Appalti ANAC** assistant uses `gpt-6-luna` to add or edit charts in the current session. Queries inherit the sidebar filters. An explicit filter in a request applies to that chart without moving the sidebar controls. The app computes the aggregates locally and sends Luna only query status and result shape. The ANAC dashboard remains available without credentials.

1. Ask `Mostrami i primi cinque centri di costo per valore dei lotti nel 2025.`
2. Follow with `Mostralo come tabella.`
3. Ask `Sostituisci la rete con l’andamento trimestrale delle aggiudicazioni.` Use **Ripristina dashboard ANAC** to restore the baseline.

To open the Analisi ANAC views below the network, ask `Mostrami dove coordinare gli acquisti`, `Confronta gara multilotto e gare a lotto unico`, or `Mostrami i fornitori che vincono insieme`. For a custom aggregate, try `Conta per trimestre i centri di costo con affidamenti diretti aggiudicati nel 2025` or `Mostrami le prime dieci coppie capofila–membro per procedure vinte insieme nel 2025`.

For the bubble network, try `Aggiungi i centri di costo alla rete`, then `Nascondi i collegamenti diretti tra centri di costo e aggiudicatari` to simplify it. Use a cost centre, a CPV category, or an awardee as a filter or highlight. For example, ask `Filtra la rete sulla categoria Cultura e sport` to show the matching lots and related nodes. The network filter applies to the graph, while the dashboard totals and tables follow the sidebar.

The [ANAC tool guide](docs/anac-tooling.md) covers extending the tools. Use the [ANAC plot-tool skill](skills/anac-plot-tools/SKILL.md) when designing a new chart or comparison. The assistant code and tool definitions live in `dashboard_agents/anac/`. The [ANAC prompts](dashboard_agents/anac/prompts/) are in its `prompts/` folder.

Open **Consumi e costi dell’assistente** in **Appalti ANAC** to see the total estimated OpenAI spend in USD and the last 25 requests. The tracker counts every API call in a request and flags calls whose token usage was unavailable. Estimates use [GPT-6 Luna Standard rates](https://developers.openai.com/api/docs/models/gpt-6-luna). History starts with the first request after setup and stores usage totals without prompt text.

History is shared across this server’s dashboard sessions and persists in `.anac-usage.sqlite3`. Set `ANAC_USAGE_DB` to a file on a writable persistent volume if the app directory is read-only or ephemeral.

The **Analisi ANAC** assistant uses the same API key and shows its own requests in **Consumi e costi dell’assistente**. The server-wide log in **Appalti ANAC** labels new requests by page. The assistant reads capped aggregates within the selected scope and can inspect up to 20 public lot records in a turn after querying those aggregates. The shipped [`ANAC_Descrizioni_Embeddings_2024-2026.sqlite3`](datasets/ANAC_Descrizioni_Embeddings_2024-2026.sqlite3) is read-only in the app. Deploy it beside the matching CSV so restarts and deployments reuse the vectors.

When replacing the ANAC CSV, run `python -m anac_embeddings` once with `OPENAI_API_KEY` set. The command sends only distinct public descriptions to the embedding endpoint, reuses unchanged vectors, resumes interrupted batches, and replaces the published file after validating coverage. Version and deploy the CSV and SQLite file together. Aggregate analysis remains available when the embedding artifact is unavailable.

## Verify

```sh
python -m unittest discover -s tests -v
```
