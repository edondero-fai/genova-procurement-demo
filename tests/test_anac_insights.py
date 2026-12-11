import csv
import json
import os
import sqlite3
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
from openai import OpenAI
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

from anac_embeddings import (
    ARTIFACT_NAME, DIMENSIONS, MODEL, SOURCE_NAME, build_embeddings, content_hash, description, read_embeddings,
    source_hash,
)
from anac_queries import AnacData, QueryError
from app import summarize_selection
from dashboard_agents.anac.insights import (
    Coordination, Evidence, Finding, InsightExchange, InsightReply, InsightResult, InsightView, PlotSelection, ReadPlot, Summary,
    coordination, displayed_plot, read_displayed_plot, resolve_plot_selection, run_insights, summarize,
)
from dashboard_agents.anac.usage import TurnUsage, save_usage, usage_history
from procurement import read_procurement
from test_anac_assistant import lot, tool

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets" / SOURCE_NAME
SUMMARY = {"metric": "lot_count", "group_by": ["quarter"], "filters": [], "limit": 30,
           "sort": "group", "comparison": "levels"}


def message(**fields):
    if "findings" in fields:
        fields.setdefault("display", "replace")
    if "description_terms" in fields:
        fields.setdefault("use_plot_selection", False)
    output = fields["commentary"] if "commentary" in fields else json.dumps(fields)
    return {"type": "message", "role": "assistant", "status": "completed", "id": "message",
            "content": [{"type": "output_text", "text": output, "annotations": []}]}


def mock_client(outputs, payloads, **kwargs):
    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "insight", "object": "response", "model": "gpt-6-luna",
                                        "created_at": 1, "status": "completed", "output": [next(outputs)],
                                        "usage": {"input_tokens": 100, "output_tokens": 11, "total_tokens": 111,
                                                  "input_tokens_details": {"cached_tokens": 5},
                                                  "output_tokens_details": {"reasoning_tokens": 0}}})

    return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)


class InsightTests(unittest.TestCase):
    def test_appalti_network_and_treemap_use_plain_text_for_selection_commentary(self):
        outputs = iter([
            message(commentary="Dettaglio della categoria nella rete."),
            message(commentary="Dettaglio del riquadro di spesa."),
            message(status="clarify", message="Quale intervallo vuoi visualizzare?"),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.sidebar.multiselect(key="anac_year").set_value([2025]).run()
            self.assertEqual(payloads, [])
            network = json.loads(app.get("bidi_component")[0].proto.json)
            category = network["categories"][0]["category"]
            selection = {"kind": "category", "key": category}
            app.session_state["anac_network"] = {"selection": selection}
            app.run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertTrue(any(item.value == "Dettaglio della categoria nella rete." for item in app.text))
            self.assertEqual(json.loads(app.get("bidi_component")[0].proto.json)["selection"], selection)
            details = next(item.value for item in app.dataframe if "Tipo di procedura" in item.value)
            self.assertEqual(set(details["Categoria CPV"]), {category})
            self.assertTrue(details["Pubblicazione"].str.startswith("2025-").all())
            self.assertEqual(json.loads(payloads[0]["input"])["dettaglio_lotti_selezionati"]["numero_lotti_distinti"],
                             len(details))

            chart = app.get("vega_lite_chart")[0]
            tile = convert_arrow_bytes_to_pandas_df(chart.proto.data.data).iloc[0].gruppo
            widgets = app._tree.get_widget_states()
            widgets.widgets.add(id=chart.proto.id).string_value = json.dumps({"selection": {"tile": [{"gruppo": tile}]}})
            app._run(widgets)
            self.assertFalse(app.exception, list(app.exception))
            self.assertTrue(any(item.value == "Dettaglio del riquadro di spesa." for item in app.text))
            self.assertEqual([json.loads(payload["input"])["grafico"] for payload in payloads],
                             ["Rete degli appalti", "Mappa delle spese"])
            self.assertTrue(all("text" not in payload and not payload["store"] for payload in payloads))

            app.text_input(key="anac_prompt").set_value("Aggiorna il dettaglio della selezione.")
            next(button for button in app.button if button.label == "Aggiorna vista").click().run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertEqual(len(payloads), 3)
            self.assertEqual(payloads[2]["text"]["format"]["type"], "json_schema")
            self.assertTrue(payloads[2]["tools"])
            self.assertEqual(json.loads(payloads[2]["input"][0]["content"])["layout"]["network_detail_selection"],
                             "category")
            usage, _ = usage_history(Path(directory) / "usage.sqlite3", view="Appalti ANAC")
            self.assertEqual(usage["requests"], 3)

    def test_selects_underlying_lots_for_coordination_category_and_procedure_groups(self):
        first = replace(lot("A", "2025-01-03", "Alfa", "10", procedure_id="G1"), cpv_code="72000000")
        second = replace(lot("B", "2025-01-04", "Beta", "20", procedure_id="G2"), cpv_code="45000000")
        finding = Finding(evidence_id="risultato-1", title="Per categoria", interpretation="Valori", chart="bar")
        selection = PlotSelection("plot-1", (0,))
        for dimension, key in (("Categoria CPV", first.category), ("Numero di gara", first.procedure_id)):
            with self.subTest(dimension=dimension):
                evidence = Evidence((first, second), (dimension,), "Lotti distinti", (((key,), 1),))
                view = InsightView("plot-1", finding, evidence, ())
                self.assertEqual(resolve_plot_selection(view, view.plot(), selection)[0], (first,))

    def test_selection_comparisons_use_the_same_series_and_skip_incomplete_periods(self):
        evidence = Evidence((), ("cost_center", "quarter"), "Lotti distinti", (
            (("A", "2025-T4"), 4), (("B", "2025-T4"), 20), (("A", "2026-T1"), 11),
            (("A", "2026-T2"), 3), (("B", "2026-T2"), 9),
        ), additive=True, partial_quarters=frozenset({"2026-T2"}))
        for kind in ("line", "heatmap", "table"):
            with self.subTest(kind=kind):
                finding = Finding(evidence_id="risultato-1", title="Per trimestre", interpretation="Valori", chart=kind)
                view = InsightView("plot-1", finding, evidence, ())
                plot = view.plot()
                self.assertEqual(summarize_selection(view, plot, PlotSelection("plot-1", (2,))),
                                 ("A · T1 2026 · Lotti distinti · 11", "Differenza rispetto a T4 2025 · +7"))
                for index in (3, 4):
                    self.assertEqual(summarize_selection(view, plot, PlotSelection("plot-1", (index,)))[1], "")
                self.assertEqual(summarize_selection(view, plot, PlotSelection("plot-1", (1, 2, 1, 99))),
                                 ("2 elementi selezionati", "Lotti distinti · da 11 a 20 · Totale selezione · 31"))

    def test_selection_share_requires_an_additive_measure_and_complete_group_coverage(self):
        evidence = Evidence((), ("cost_center",), "Valore dei lotti", (
            (("A",), Decimal("100.00")), (("B",), Decimal("25.01")), (("C",), None),
        ), money=True, additive=True)
        view = InsightView("plot-1", Finding(evidence_id="risultato-1", title="Per centro",
                           interpretation="Valori", chart="bar"), evidence, ())

        def detail(indices, **updates):
            current = replace(view, evidence=replace(evidence, **updates))
            return summarize_selection(current, current.plot(), PlotSelection("plot-1", indices))[1]

        self.assertEqual(detail((1,)), "2º posto su 2 gruppi visibili · 20,01% del totale nel perimetro")
        self.assertEqual(detail((1,), omitted=2), "2º posto su 2 gruppi visibili")
        self.assertEqual(detail((1,), additive=False), "2º posto su 2 gruppi visibili")
        self.assertEqual(detail((0, 1), additive=False), "Valore dei lotti (€) · da € 25,01 a € 100,00")

    def test_metric_details_open_locally_and_can_be_attached_explicitly(self):
        outputs = iter([message(commentary=" "), message(commentary="Il totale riguarda il solo 2025.")])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("app.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_string('''
import os
from pathlib import Path
from app import show_insight_result
from dashboard_agents.anac.insights import Evidence, Finding, InsightResult

finding = Finding(evidence_id="risultato-1", title="Totale", interpretation="Valori", chart="metric")
evidence = Evidence((), (), "Lotti distinti", (((), 42),))
show_insight_result(InsightResult((), ("Anno di pubblicazione · 2025",), ((finding, evidence),)),
                    usage_path=Path(os.environ["ANAC_USAGE_DB"]))
''').run()
            app.button(key="insight_metric_plot-1_0").click().run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertTrue(any(item.value == "Lotti distinti · 42" for item in app.text))
            self.assertNotIn("insight_plot_selection", app.session_state)
            app.button(key="insight_attach_plot-1").click().run()
            self.assertEqual(app.session_state["insight_plot_selection"], PlotSelection("plot-1", (0,)))
            self.assertEqual(len(payloads), 1)
            app.button(key="insight_commentary_retry_plot-1").click().run()
            self.assertTrue(any(item.value == "Il totale riguarda il solo 2025." for item in app.text))
            self.assertEqual(len(payloads), 2)
            app.button(key="insight_metric_plot-1_0").click().run()
            self.assertFalse(any(item.value == "Lotti distinti · 42" for item in app.text))

    def test_usage_migrates_existing_rows_and_filters_by_page(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "usage.sqlite3"
            started = datetime.now(UTC)
            usage = TurnUsage(calls=1)
            usage.add({"input_tokens": 100, "output_tokens": 11})
            save_usage(path, started, "gpt-6-luna", True, usage)
            with sqlite3.connect(path) as db:
                db.execute("ALTER TABLE assistant_usage DROP COLUMN view")
            self.assertEqual(usage_history(path, view="Analisi ANAC"), (None, []))
            save_usage(path, started, "gpt-6-luna", True, usage, view="Appalti ANAC")
            save_usage(path, started, "gpt-6-luna", False, usage, view="Analisi ANAC")
            summary, recent = usage_history(path, view="Analisi ANAC")
            self.assertEqual((summary["requests"], summary["tokens"], recent[0]["completed"]), (1, 111, 0))
            summary, recent = usage_history(path)
            self.assertEqual(summary["requests"], 3)
            self.assertEqual([row["view"] for row in recent], ["Analisi ANAC", "Appalti ANAC", None])

    def test_artifact_covers_the_shipped_snapshot_and_refresh_reuses_vectors(self):
        expected = {content_hash(description(lot.title)) for lot in read_procurement(SOURCE)}
        self.assertEqual(read_embeddings(SOURCE.with_name(ARTIFACT_NAME), source_hash(SOURCE)).keys(), expected)
        client = Mock()
        client.embeddings.create.side_effect = lambda **request: SimpleNamespace(
            model=MODEL, data=[SimpleNamespace(index=index, embedding=[1, *([0] * (DIMENSIONS - 1))])
                               for index, _ in enumerate(request["input"])],
        )
        with TemporaryDirectory() as directory:
            copied = Path(directory) / SOURCE.name
            artifact = Path(directory) / ARTIFACT_NAME
            with SOURCE.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                first, second = next(reader), next(reader)
            with copied.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerow(first)
            self.assertEqual(build_embeddings(client, copied, artifact), (1, 1))
            self.assertEqual(client.embeddings.create.call_args.kwargs["input"], [description(first["oggetto_lotto"])])
            with copied.open("a", encoding="utf-8", newline="") as destination:
                csv.DictWriter(destination, fieldnames=reader.fieldnames).writerow(second)
            with self.assertRaises(ValueError):
                read_embeddings(artifact, source_hash(copied))
            self.assertEqual(build_embeddings(client, copied, artifact), (2, 1))
            self.assertEqual(build_embeddings(client, copied, artifact), (2, 0))
            self.assertEqual(client.embeddings.create.call_count, 2)

    def test_summaries_align_years_and_coordination_deduplicates_lots(self):
        lots = tuple(replace(lot(cig, date, center, "10", procedure_id=procedure), title=cig) for
                     cig, date, center, procedure in [("A", "2025-01-03", "Alfa", "1"),
                     ("B", "2025-01-10", "Beta", "2"), ("C", "2025-01-12", "Gamma", "3"),
                     ("D", "2025-12-20", "Alfa", "4"), ("E", "2026-01-11", "Alfa", "5")])
        data = AnacData(lots, (), {}, {})
        evidence = summarize(data, lots, Summary(**{**SUMMARY, "comparison": "year_delta", "group_by": []}))
        self.assertEqual(evidence.rows, (((), -1),))
        self.assertIn("11/01", evidence.note)
        vectors = {content_hash(item.title): np.array([1, 0], dtype=np.float32) for item in lots}
        request = Coordination(kind="similar", filters=[])
        matches = coordination(data, lots[:3], request, vectors, False)
        self.assertEqual(len(matches.pairs), 3)
        self.assertEqual(matches.rows, (((lots[0].category,), 3),))
        self.assertFalse(coordination(data, lots[:3], request, vectors, True).pairs)
        with self.assertRaisesRegex(QueryError, "non disponibili"):
            coordination(data, lots, request, {}, False)

    def test_similarity_only_pairs_awarded_lots(self):
        lots = (
            replace(lot("A", "2025-01-03", "Alfa", "10", procedure_id="1"), title="A"),
            replace(lot("B", "2025-01-07", "Beta", "10", procedure_id="2"), title="B"),
            replace(lot("C", "2025-01-09", "Gamma", "10", procedure_id="3"), title="C", outcome="IN CORSO"),
        )
        data = AnacData(lots, (), {}, {})
        vectors = {content_hash(item.title): np.array([1, 0], dtype=np.float32) for item in lots}
        request = Coordination(kind="similar", filters=[])
        evidence = coordination(data, lots, request, vectors, False)
        self.assertEqual([(left.cig, right.cig) for _, _, left, right in evidence.pairs], [("A", "B")])
        self.assertIn("Vettori per 2 lotti su 2", evidence.note)
        with self.assertRaisesRegex(QueryError, "Nessun lotto aggiudicato"):
            coordination(data, lots[-1:], request, vectors, False)

    def test_inspection_requires_prior_evidence_and_respects_locked_scope_and_total_cap(self):
        visible = tuple(replace(lot(f"A{i}", "2025-01-03", "Alfa", "10"), title="x" * 400) for i in range(25))
        outside = replace(lot("B", "2026-01-03", "Beta", "10"), title="outside scope")
        other_center = replace(outside, cig="C", publication_year=2025, published_on="2025-01-03")
        records = {"evidence_id": "risultato-2", "reason": "Verifica la tipologia degli oggetti.",
                   "filters": [], "limit": 15}
        outputs = iter([
            message(filters=[{"dimension": "cost_center", "values": ["Alfa"]}], description_terms=[], clarification=None),
            tool("inspect_lots", records, "before"), tool("summarize_lots", SUMMARY, "summary"),
            tool("inspect_lots", records, "first"), tool("inspect_lots", records, "second"),
            message(findings=[{"title": "Frequenza", "interpretation": "Verificare il trimestre.",
                               "chart": "line", "evidence_id": "risultato-2"}], message=None),
        ])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            result = run_insights(client, "Qual è la frequenza per Alfa?", (*visible, outside, other_center),
                                  (*visible, other_center), ("2025",), {}, TurnUsage(),
                                  exploratory=False, selected_center=False)
        self.assertEqual(len(result.lots), 25)
        self.assertEqual(result.inspected, 20)
        self.assertEqual(result.findings[0][1].rows, ((("2025-T1",), 25),))
        self.assertIn("error", json.loads(payloads[2]["input"][-1]["output"]))
        first = json.loads(payloads[4]["input"][-1]["output"])["records"]
        self.assertEqual(len(first), 15)
        recent = json.loads(payloads[5]["input"][-1]["output"])
        self.assertEqual(len(recent["records"]), 5)
        self.assertTrue({item["cig"] for item in first}.isdisjoint(item["cig"] for item in recent["records"]))
        self.assertTrue(all(len(item["description"]) == 300 for item in recent["records"]))
        self.assertNotIn("outside scope", json.dumps(payloads))
        self.assertNotIn("x" * 300, json.dumps(payloads[:4]))

    def test_malformed_conclusion_is_retried_with_the_same_tool_evidence(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        conclusion = message(findings=[{"title": "Frequenza", "interpretation": "Verificare il trimestre.",
                                        "chart": "line", "evidence_id": "risultato-1"}], message=None)
        for invalid_text in ("Nel perimetro emerge un trimestre.", ""):
            with self.subTest(invalid_text=invalid_text):
                malformed = message()
                malformed["content"][0]["text"] = invalid_text
                outputs = iter([tool("summarize_lots", SUMMARY, "summary"), malformed, conclusion])
                payloads = []
                usage = TurnUsage()
                with mock_client(outputs, payloads, api_key="test") as client:
                    result = run_insights(client, "Analizza", lots, lots, ("2025",), {}, usage,
                                          exploratory=True, selected_center=False)
                self.assertEqual(payloads[2]["input"], payloads[1]["input"])
                self.assertIn("one JSON object", payloads[2]["instructions"])
                self.assertEqual(usage.calls, 3)
                self.assertEqual(result.findings[0][1].rows, ((("2025-T1",), 1),))

    def test_persistent_malformed_conclusion_has_a_specific_error(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        malformed = message()
        malformed["content"][0]["text"] = ""
        outputs = iter([malformed, malformed])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            with self.assertRaisesRegex(QueryError, "nel formato richiesto"):
                run_insights(client, "Analizza", lots, lots, ("2025",), {}, TurnUsage(),
                             exploratory=True, selected_center=False)
        self.assertEqual(len(payloads), 2)

    def test_unverifiable_finding_can_be_replaced_with_fresh_evidence(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        candidate = {"title": "Frequenza", "interpretation": "Verificare il trimestre.", "chart": "line"}
        outputs = iter([
            message(findings=[{**candidate, "evidence_id": "missing"}], message=None),
            tool("summarize_lots", SUMMARY, "summary"),
            message(findings=[{**candidate, "evidence_id": "risultato-1"}], message=None),
        ])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            result = run_insights(client, "Analizza", lots, lots, ("2025",), {}, TurnUsage(),
                                  exploratory=True, selected_center=False)
        feedback = json.loads(payloads[1]["input"][-1]["content"])["finding_validation"]
        self.assertEqual(feedback["rejected_evidence_ids"], ["missing"])
        self.assertEqual(result.findings[0][1].rows, ((("2025-T1",), 1),))

    def test_repeated_validation_failure_keeps_verified_findings(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        candidate = {"title": "Frequenza", "interpretation": "Verificare il trimestre.", "chart": "line",
                     "evidence_id": "risultato-1"}
        conclusion = message(findings=[candidate, {**candidate, "title": "Duplicato"}], message=None)
        outputs = iter([tool("summarize_lots", SUMMARY, "summary"), conclusion, conclusion])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            result = run_insights(client, "Analizza", lots, lots, ("2025",), {}, TurnUsage(),
                                  exploratory=True, selected_center=False)
        feedback = json.loads(payloads[2]["input"][-1]["content"])["finding_validation"]
        self.assertEqual(feedback["accepted_evidence_ids"], ["risultato-1"])
        self.assertEqual([finding.title for finding, _ in result.findings], ["Frequenza"])

    def test_plot_retrieval_preserves_precision_missing_values_and_pagination(self):
        finding = Finding(evidence_id="risultato-1", title="Valore dei lotti per trimestre",
                          interpretation="Controlla il periodo.", chart="line")
        evidence = Evidence((), ("quarter",), "Valore dei lotti", (
            (("2025-T1",), Decimal("123456789012345.67")),
            (("2025-T2",), None),
            (("2025-T3",), Decimal("0.00")),
        ), money=True)
        plot = displayed_plot("plot-1", finding, evidence)
        request = ReadPlot(plot_id="plot-1", filters=[{"dimension": "quarter", "values": ["T1 2025", "T2 2025"]}],
                           offset=0, limit=1)
        page = read_displayed_plot(plot, request)
        self.assertEqual(page["columns"], ("Trimestre di pubblicazione", "Valore dei lotti (€)"))
        self.assertEqual(page["units"], {"Valore dei lotti (€)": "EUR"})
        self.assertEqual(page["rows"], [("T1 2025", "123456789012345.67")])
        self.assertEqual((page["total_matching_rows"], page["next_offset"]), (2, 1))
        page = read_displayed_plot(plot, request.model_copy(update={"offset": 1}))
        self.assertEqual(page["rows"], [("T2 2025", None)])
        self.assertIsNone(page["next_offset"])

    def test_follow_up_can_clarify_and_cannot_retrieve_a_stale_plot(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        evidence = Evidence(lots, ("quarter",), "Lotti distinti", ((("2025-T1",), 1),))
        findings = tuple(
            (Finding(evidence_id=f"risultato-{i}", title=f"Frequenza {i}",
                     interpretation="Controlla il periodo.", chart="line"), evidence)
            for i in range(1, 3)
        )
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            tool("read_displayed_plot", {"plot_id": "plot-3", "filters": [], "offset": 0, "limit": 1}, "stale"),
            message(display="keep", findings=[], message="A quale dei due grafici ti riferisci?"),
        ])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            result = run_insights(client, "Qual è il picco di quel grafico?", lots, lots, ("2025",), {}, TurnUsage(),
                                  exploratory=False, selected_center=False,
                                  displayed=InsightResult(lots, ("2025",), findings))
        self.assertEqual(result, InsightReply("A quale dei due grafici ti riferisci?"))
        self.assertIn("non è visualizzato", json.loads(payloads[2]["input"][-1]["output"])["error"])
        for request in payloads[:2]:
            context = json.loads(request["input"][0]["content"])["displayed_plots"]
            self.assertEqual([plot["plot_id"] for plot in context], ["plot-1", "plot-2"])
            self.assertTrue(all("rows" not in plot for plot in context))

    def test_sends_last_six_completed_exchanges_to_both_model_steps(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        history = [InsightExchange(f"Domanda {i}", f"Risposta {i}", int(i >= 7)) for i in range(1, 9)]
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            message(display="keep", findings=[], message="Mi hai chiesto la Domanda 8."),
        ])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            result = run_insights(client, "Qual era la mia ultima domanda?", lots, lots, ("2025",), {}, TurnUsage(),
                                  exploratory=False, selected_center=False, history=history, display_revision=1,
                                  display_change="Filtri aggiornati · Anni di pubblicazione · 2025")
        self.assertEqual(result, InsightReply("Mi hai chiesto la Domanda 8."))
        for payload in payloads:
            context = json.loads(payload["input"][0]["content"])
            self.assertEqual(context["request"], "Qual era la mia ultima domanda?")
            self.assertEqual(context["displayed_plots"], [])
            self.assertIn("Filtri aggiornati", context["display_change"])
            self.assertEqual(context["chat_history"], [
                {"question": f"Domanda {i}", "reply": f"Risposta {i}", "display_changed_since": i < 7}
                for i in range(3, 9)
            ])

    def test_related_table_uses_the_source_values_and_appears_before_the_next_finding(self):
        table = {"source_plot_id": "plot-1", "evidence_id": None, "chart": "table",
                 "title": "Tabella della frequenza", "interpretation": None}
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            tool("summarize_lots", SUMMARY, "count"),
            tool("summarize_lots", {**SUMMARY, "metric": "lot_amount"}, "value"),
            message(findings=[
                {"title": "Frequenza trimestrale", "interpretation": "Esamina i trimestri più attivi.",
                 "chart": "line", "evidence_id": "risultato-1"},
                {"title": "Valore trimestrale", "interpretation": "Esamina il valore dei lotti.",
                 "chart": "line", "evidence_id": "risultato-2"},
            ], message=None),
            message(filters=[], description_terms=[], clarification=None),
            tool("add_related_plot", {**table, "source_plot_id": "plot-3"}, "missing-source"),
            tool("add_related_plot", table, "table"),
            message(display="keep", findings=[], message="Ho aggiunto la tabella sotto il grafico."),
            message(commentary="La riga selezionata può essere confrontata con il trimestre precedente."),
            message(filters=[], description_terms=[], clarification=None),
            tool("read_displayed_plot", {"plot_id": "plot-4", "filters": [], "offset": 0, "limit": 30}, "read-table"),
            message(display="keep", findings=[], message="Ecco i valori della tabella."),
            message(filters=[], description_terms=[], clarification=None),
            tool("add_related_plot", {**table, "source_plot_id": "plot-2", "title": "Tabella del valore"}, "value-table"),
            message(display="keep", findings=[], message="Ho aggiunto la tabella del valore."),
            message(filters=[], description_terms=[], clarification=None),
            tool("add_related_plot", {**table, "source_plot_id": "plot-4", "chart": "bar",
                                      "title": "Barre della frequenza"}, "frequency-bars"),
            message(display="keep", findings=[], message="Ho sostituito la tabella della frequenza con le barre."),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()

            def submit(prompt):
                app.text_input(key="insight_prompt").set_value(prompt)
                next(button for button in app.button if button.label == "Invia domanda").click().run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertFalse(app.error, list(app.error))

            submit("Mostra frequenza e valore dei lotti per trimestre.")
            submit("Aggiungi una tabella con gli stessi dati del primo grafico.")
            titles = ("Frequenza trimestrale", "Tabella della frequenza", "Valore trimestrale")
            self.assertEqual([heading.value for heading in app.markdown if heading.value in
                              {f"#### {title}" for title in titles}], [f"#### {title}" for title in titles])
            self.assertTrue(any("Grafico di origine · Frequenza trimestrale" in item.value for item in app.caption))
            source = next(chart for chart in app.get("vega_lite_chart")
                          if json.loads(chart.proto.spec).get("description") == titles[0])
            source_rows = convert_arrow_bytes_to_pandas_df(source.proto.data.data)
            table_widget = next(item for item in app.dataframe if "Lotti distinti" in item.value)
            table_rows = table_widget.value
            self.assertEqual(table_rows.values.tolist(), source_rows[table_rows.columns].values.tolist())
            self.assertIn("non è visualizzato", json.loads(payloads[6]["input"][-1]["output"])["error"])
            self.assertEqual(json.loads(payloads[7]["input"][-1]["output"])["plot_id"], "plot-4")
            widgets = app._tree.get_widget_states()
            widgets.widgets.add(id=table_widget.proto.id).string_value = json.dumps({"selection": {"rows": [1]}})
            app._run(widgets)
            self.assertFalse(app.exception, list(app.exception))
            self.assertEqual(app.session_state["insight_plot_candidate"], PlotSelection("plot-4", (1,)))
            self.assertTrue(any(f"{table_rows.iloc[1, 0]} · Lotti distinti" in item.value for item in app.text))
            self.assertEqual(len(payloads), 9)
            self.assertTrue(any("La riga selezionata" in item.value for item in app.text))

            submit("Quali valori mostra il secondo elemento?")
            context = json.loads(payloads[9]["input"][0]["content"])["displayed_plots"]
            self.assertEqual([(plot["plot_id"], plot["position"], plot["source_plot_id"]) for plot in context],
                             [("plot-1", 1, None), ("plot-4", 2, "plot-1"), ("plot-2", 3, None)])
            self.assertEqual(json.loads(payloads[11]["input"][-1]["output"])["rows"], table_rows.values.tolist())
            app.button(key="insight_attach_plot-4").click().run()
            submit("Aggiungi una tabella con il valore trimestrale.")
            self.assertEqual(app.session_state["insight_plot_selection"], PlotSelection("plot-4", (1,)))
            submit("Trasforma la tabella della frequenza in un grafico a barre.")
            views = list(app.session_state["insight_result"].views())
            self.assertEqual([(view.finding.title, view.source_plot_id) for view in views], [
                ("Frequenza trimestrale", None), ("Barre della frequenza", "plot-1"),
                ("Valore trimestrale", None), ("Tabella del valore", "plot-2"),
            ])
            self.assertNotIn("#### Tabella della frequenza", [heading.value for heading in app.markdown])
            self.assertIn("#### Barre della frequenza", [heading.value for heading in app.markdown])
            self.assertNotIn("insight_plot_candidate", app.session_state)
            self.assertNotIn("insight_plot_selection", app.session_state)
            app.multiselect(key="insight_years").set_value([2025]).run()
            self.assertNotIn("insight_result", app.session_state)

    def test_existing_detail_chains_show_only_the_latest_detail_per_main_plot(self):
        source = Finding(evidence_id="risultato-1", title="Frequenza", interpretation="Controlla il periodo.",
                         chart="line")
        evidence = Evidence((), ("quarter",), "Lotti distinti", ((("2025-T1",), 1),))
        first_detail = InsightView("plot-4", source, evidence, (), "plot-1")
        other_detail = replace(first_detail, plot_id="plot-5", source_plot_id="plot-2")
        nested_detail = replace(first_detail, plot_id="plot-6", source_plot_id="plot-4")
        displayed = InsightResult((), (), ((source, evidence), (source, evidence)),
                                  additional_plots=(first_detail, other_detail, nested_detail))
        self.assertEqual([(view.plot_id, view.source_plot_id) for view in displayed.views()], [
            ("plot-1", None), ("plot-6", "plot-1"), ("plot-2", None), ("plot-5", "plot-2"),
        ])

    def test_related_comparison_can_use_new_evidence(self):
        lots = (lot("A", "2025-01-03", "Alfa", "10"),)
        source = Finding(evidence_id="risultato-1", title="Frequenza", interpretation="Controlla il periodo.",
                         chart="line")
        source_evidence = Evidence(lots, ("quarter",), "Lotti distinti", ((("2025-T1",), 1),))
        displayed = InsightResult(lots, ("2025",), ((source, source_evidence),))
        request = {"source_plot_id": "plot-1", "evidence_id": "risultato-1", "chart": "bar",
                   "title": "Valore per trimestre", "interpretation": "Confronta il valore con la frequenza."}
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            tool("summarize_lots", {**SUMMARY, "metric": "lot_amount"}, "value"),
            tool("add_related_plot", {**request, "chart": "heatmap"}, "invalid-format"),
            tool("add_related_plot", request, "bar"),
            message(display="keep", findings=[], message="Ho aggiunto il valore sotto la frequenza."),
        ])
        payloads = []
        with mock_client(outputs, payloads, api_key="test") as client:
            reply = run_insights(client, "Aggiungi il valore in un grafico a barre accanto alla frequenza.",
                                 lots, lots, ("2025",), {}, TurnUsage(), exploratory=False,
                                 selected_center=False, displayed=displayed)
        original, related = reply.updated_display.views()
        self.assertIs(original.evidence, source_evidence)
        self.assertEqual(related.source_plot_id, original.plot_id)
        self.assertEqual(related.evidence.rows, ((("2025-T1",), Decimal("10")),))
        self.assertTrue(related.evidence.money)
        self.assertFalse(displayed.additional_plots)
        self.assertIn("non è compatibile", json.loads(payloads[3]["input"][-1]["output"])["error"])

    def test_plot_selection_preserves_exact_groups_and_can_leave_comparison_scope_open(self):
        lots = (
            lot("A", "2025-01-03", "Alfa", "10"), lot("B", "2025-04-03", "Beta", "10"),
            lot("C", "2025-01-03", "Beta", "10"), lot("D", "2025-04-03", "Alfa", "10"),
        )
        finding = Finding(evidence_id="risultato-1", title="Frequenza", interpretation="Controlla i trimestri.",
                          chart="heatmap")
        rows = ((("2025-T1", "Alfa"), 1), (("2025-T2", "Beta"), 1),
                (("2025-T1", "Beta"), 1), (("2025-T2", "Alfa"), 1))
        evidence = Evidence(lots, ("quarter", "cost_center"), "Lotti distinti", rows)
        displayed = InsightResult(lots, ("2025",), ((finding, evidence),))
        for use_selection, expected_count in [(True, 2), (False, 4)]:
            with self.subTest(use_selection=use_selection):
                outputs = iter([
                    message(filters=[], description_terms=[], clarification=None, use_plot_selection=use_selection),
                    tool("summarize_lots", {**SUMMARY, "group_by": []}, "count"),
                    message(display="keep", findings=[], message="Conteggio completato."),
                ])
                payloads = []
                with mock_client(outputs, payloads, api_key="test") as client:
                    run_insights(
                        client, "Analizza la selezione.", lots, lots, ("2025",), {}, TurnUsage(),
                        exploratory=False, selected_center=False, displayed=displayed,
                        plot_selection=PlotSelection("plot-1", (0, 1)),
                    )
                context = json.loads(payloads[1]["input"][0]["content"])["selected_plot"]
                self.assertEqual(context["groups"], [
                    {"quarter": "2025-T1", "cost_center": "Alfa"},
                    {"quarter": "2025-T2", "cost_center": "Beta"},
                ])
                self.assertEqual(json.loads(payloads[2]["input"][-1]["output"])["rows"], [[[], expected_count]])

    def test_chart_selection_is_attached_to_chat_and_removable(self):
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            tool("summarize_lots", SUMMARY, "quarters"),
            message(findings=[{"title": "Frequenza", "interpretation": "Esamina i trimestri.",
                               "chart": "line", "evidence_id": "risultato-1"}], message=None),
            message(commentary="La selezione mostra il primo trimestre del grafico."),
            message(commentary="I due trimestri selezionati mostrano come varia la frequenza nel semestre."),
            message(filters=[], description_terms=[], clarification=None, use_plot_selection=True),
            tool("summarize_lots", {**SUMMARY, "group_by": ["cost_center"]}, "centers"),
            message(display="keep", findings=[], message="Analisi della selezione completata."),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()

            def submit(prompt):
                app.text_input(key="insight_prompt").set_value(prompt)
                next(button for button in app.button if button.label == "Invia domanda").click().run()
                self.assertFalse(app.exception, list(app.exception))

            submit("Mostrami la frequenza per trimestre.")
            chart = next(chart for chart in app.get("vega_lite_chart")
                         if json.loads(chart.proto.spec).get("description") == "Frequenza")

            def select(**selection):
                widgets = app._tree.get_widget_states()
                widgets.widgets.add(id=chart.proto.id).string_value = json.dumps({"selection": selection})
                app._run(widgets)
                self.assertFalse(app.exception, list(app.exception))

            select(insight_marks=[{"_plot_row": 0}], insight_area={})
            self.assertEqual(app.session_state["insight_plot_candidate"].row_indices, (0,))
            self.assertTrue(any("T1 2024 · Lotti distinti" in item.value for item in app.text))
            self.assertNotIn("insight_plot_selection", app.session_state)
            self.assertTrue(any(item.value == "La selezione mostra il primo trimestre del grafico." for item in app.text))
            select(insight_marks=[], insight_area={"Trimestre di pubblicazione": ["T1 2025", "T2 2025"]})
            self.assertTrue(any("2 elementi selezionati" == item.value for item in app.text))
            self.assertTrue(any("Totale selezione" in item.value for item in app.caption))
            self.assertEqual(len(payloads), 5)
            selection_context = json.loads(payloads[4]["input"])
            self.assertEqual([row["valori"]["Trimestre di pubblicazione"]
                              for row in selection_context["righe_visualizzate"] if row["selezionata"]],
                             ["T1 2025", "T2 2025"])
            breakdown = selection_context["dettaglio_lotti_selezionati"]
            detail_table = next(item.value for item in app.dataframe if "Tipo di procedura" in item.value)
            self.assertEqual(breakdown["numero_lotti_distinti"], len(detail_table))
            self.assertTrue(detail_table["Pubblicazione"].str[:7].between("2025-01", "2025-06").all())
            self.assertIn("Oggetto del lotto", detail_table)
            self.assertIn("Importo di aggiudicazione (€)", detail_table)
            largest = selection_context["lotti_selezionati_di_maggior_valore"]
            self.assertEqual(len(largest), 3)
            self.assertTrue({row["CIG"] for row in largest}.issubset(detail_table["CIG"]))
            self.assertNotIn("Oggetto del lotto", largest[0])
            self.assertFalse(payloads[4]["store"])
            self.assertNotIn("text", payloads[4])
            select(insight_marks=[{"_plot_row": 0}], insight_area={})
            select(insight_marks=[], insight_area={"Trimestre di pubblicazione": ["T1 2025", "T2 2025"]})
            self.assertEqual(len(payloads), 5)
            self.assertEqual(app.button(key="insight_attach_plot-1").label, "Usa selezione in chat")
            app.button(key="insight_attach_plot-1").click().run()
            attach_button = app.button(key="insight_attach_plot-1")
            self.assertEqual(attach_button.label, "Selezione aggiunta alla chat")
            self.assertEqual(attach_button.proto.type, "primary")
            self.assertEqual(attach_button.proto.icon, ":material/check:")
            self.assertTrue(any("Selezione · Frequenza · T1 2025, T2 2025" in caption.value
                                for caption in app.get("popover")[0].caption))
            submit("Quali centri ci sono in questa selezione?")
            context = json.loads(payloads[5]["input"][0]["content"])["selected_plot"]
            self.assertEqual(context["groups"], [{"quarter": "2025-T1"}, {"quarter": "2025-T2"}])
            self.assertIn("Selezione · Frequenza", json.loads(payloads[6]["input"][1]["content"])["effective_scope"])
            app.button(key="insight_remove_plot_selection").click().run()
            self.assertNotIn("insight_plot_selection", app.session_state)
            self.assertFalse(any("Selezione · Frequenza" in caption.value for caption in app.get("popover")[0].caption))
            self.assertEqual(app.button(key="insight_attach_plot-1").proto.type, "secondary")

    def test_explicit_similarity_scatter_can_use_award_or_publication_dates(self):
        finding = {"title": "Coppie per data di aggiudicazione", "interpretation": "Confronta le date delle coppie.",
                   "chart": "award_pairs", "evidence_id": "risultato-1"}
        related = {"source_plot_id": "plot-1", "evidence_id": None, "chart": "pairs",
                   "title": "Coppie per data di pubblicazione", "interpretation": None}
        table = {**related, "chart": "table", "title": "Valori delle coppie aggiudicate"}
        read = {"plot_id": "plot-4", "filters": [], "offset": 0, "limit": 30}
        outputs = iter([
            message(filters=[], description_terms=[], clarification=None),
            tool("find_coordination", {"kind": "similar", "filters": []}, "similar"),
            message(findings=[finding], message=None),
            message(filters=[], description_terms=[], clarification=None),
            tool("add_related_plot", related, "publication-dates"),
            tool("read_displayed_plot", read, "read-publication-dates"),
            tool("add_related_plot", table, "table"),
            tool("read_displayed_plot", read, "read-replaced-plot"),
            message(display="keep", findings=[], message="La tabella è ora il dettaglio del grafico."),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()

            def submit(prompt):
                app.text_input(key="insight_prompt").set_value(prompt)
                next(button for button in app.button if button.label == "Invia domanda").click().run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertFalse(app.warning, list(app.warning))
                self.assertFalse(app.error, list(app.error))

            def scatter(title, x_field):
                chart = next(chart for chart in app.get("vega_lite_chart")
                             if json.loads(chart.proto.spec).get("description") == title)
                spec = json.loads(chart.proto.spec)
                self.assertEqual(spec["mark"]["type"], "circle")
                self.assertEqual(spec["encoding"]["x"]["field"], x_field)
                self.assertEqual(spec["encoding"]["y"]["field"], "Similarità coseno")
                return convert_arrow_bytes_to_pandas_df(chart.proto.data.data)

            submit("Mostra le coppie simili con i giorni tra le aggiudicazioni sull'asse X e la similarità coseno sull'asse Y.")
            award_days = "Giorni tra le aggiudicazioni"
            award_rows = scatter(finding["title"], award_days)
            evidence = app.session_state["insight_result"].findings[0][1]
            self.assertGreater(len(evidence.rows), 1)
            self.assertLess(len(award_rows), len(evidence.pairs))
            expected = [(abs((datetime.fromisoformat(left.awarded_on) - datetime.fromisoformat(right.awarded_on)).days),
                         score, left.cig, right.cig)
                        for score, _, left, right in evidence.pairs if left.awarded_on and right.awarded_on]
            self.assertEqual(list(award_rows[[award_days, "Similarità coseno", "CIG 1", "CIG 2"]]
                                  .itertuples(index=False, name=None)), expected)
            self.assertTrue(any(f"Date di aggiudicazione per {len(award_rows)} coppie su {len(evidence.pairs)}"
                                in item.value for item in app.caption))

            submit("Verifica il grafico per data di pubblicazione, poi mostra una tabella con i valori del primo grafico.")
            publication_rows = json.loads(payloads[6]["input"][-1]["output"])["rows"]
            self.assertEqual([row[0] for row in publication_rows], [gap for _, gap, _, _ in evidence.pairs[:30]])
            self.assertIn("non è visualizzato", json.loads(payloads[8]["input"][-1]["output"])["error"])
            self.assertNotIn(f"#### {related['title']}", [heading.value for heading in app.markdown])
            pair_table = next(item.value for item in app.dataframe if list(item.value) == [award_days, "Similarità coseno"])
            self.assertEqual(pair_table.values.tolist(), award_rows[pair_table.columns].values.tolist())

    def test_follow_up_on_three_similarity_points_inspects_exact_lots_and_repairs_reply(self):
        finding = {"title": "Acquisti simili", "interpretation": "Confronta le descrizioni.",
                   "chart": "bar", "evidence_id": "risultato-1"}
        reply = "I tre punti mostrano coppie di lotti di progettazione e ingegneria."
        outputs = iter([
            tool("find_coordination", {"kind": "similar", "filters": []}, "similar"),
            message(findings=[finding], message=None),
            message(commentary="Le coppie selezionate hanno distanze di pubblicazione diverse."),
            message(filters=[], description_terms=[], clarification=None, use_plot_selection=True),
            tool("inspect_lots", {"evidence_id": "coppie-selezionate", "filters": [], "limit": 20,
                                  "reason": "Identifica gli oggetti dei lotti delle tre coppie."}, "selected-lots"),
            message(display="keep", findings=[finding], message=reply),
            message(display="keep", findings=[], message=reply),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()
            widgets = app._tree.get_widget_states()
            selection = widgets.widgets.add(id=app.get("vega_lite_chart")[0].proto.id)
            selection.string_value = json.dumps({"selection": {"tile": [{"gruppo": "Progettazione e ingegneria"}]}})
            app._run(widgets)
            app.button(key="insight_analyze").click().run()
            self.assertFalse(app.exception, list(app.exception))
            result = app.session_state["insight_result"]
            pairs = result.findings[0][1].pairs
            chart = next(chart for chart in app.get("vega_lite_chart")
                         if json.loads(chart.proto.spec).get("description") == finding["title"])
            indices = (0, 2, 3)
            expected_pairs = [(pairs[index][2].cig, pairs[index][3].cig) for index in indices]
            widgets = app._tree.get_widget_states()
            widgets.widgets.add(id=chart.proto.id).string_value = json.dumps({"selection": {
                "insight_marks": [{"_plot_row": index} for index in indices], "insight_area": {},
            }})
            app._run(widgets)
            self.assertTrue(any(item.value == "3 coppie selezionate" for item in app.text))
            self.assertTrue(any("Similarità coseno" in item.value and "Giorni" in item.value for item in app.caption))
            self.assertEqual(len(payloads), 3)
            commentary_rows = json.loads(payloads[2]["input"])["righe_visualizzate"]
            self.assertEqual([tuple(lot["CIG"] for lot in row["valori"]["Coppia"])
                              for row in commentary_rows if row["selezionata"]], expected_pairs)
            detail_table = next(item.value for item in app.dataframe if "Tipo di procedura" in item.value)
            self.assertCountEqual(detail_table["CIG"], {cig for pair in expected_pairs for cig in pair})
            self.assertTrue(all("Pubblicazione" in lot for row in commentary_rows if row["selezionata"]
                                for lot in row["valori"]["Coppia"]))
            self.assertTrue(all("Pubblicazione" not in lot for row in commentary_rows if not row["selezionata"]
                                for lot in row["valori"]["Coppia"]))
            self.assertNotIn("Oggetto", payloads[2]["input"])
            app.button(key="insight_attach_plot-1").click().run()
            app.text_input(key="insight_prompt").set_value("Quali lotti ci sono in questi tre punti?")
            next(button for button in app.button if button.label == "Invia domanda").click().run()

            self.assertFalse(app.exception, list(app.exception))
            self.assertFalse(app.warning, list(app.warning))
            self.assertFalse(app.error, list(app.error))
            self.assertIn(reply, app.get("popover")[0].chat_message[-1].text[0].value)
            self.assertEqual(app.session_state["insight_result"], result)
            self.assertEqual(app.session_state["insight_plot_selection"], PlotSelection("plot-1", indices))
            groups = json.loads(payloads[4]["input"][0]["content"])["selected_plot"]["groups"]
            self.assertEqual([(group["CIG 1"], group["CIG 2"]) for group in groups], expected_pairs)
            output = json.loads(payloads[5]["input"][-1]["output"])
            self.assertCountEqual([record["cig"] for record in output["records"]],
                                  {cig for pair in expected_pairs for cig in pair})
            self.assertTrue(all(record["description"] for record in output["records"]))
            self.assertEqual(payloads[6]["tools"], [])

            treemap = app.get("vega_lite_chart")[0]
            app.button(key="insight_reset").click().run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertNotIn("insight_result", app.session_state)
            self.assertNotIn("insight_plot_selection", app.session_state)
            self.assertNotIn("insight_plot_candidate", app.session_state)
            self.assertNotIn("insight_selection_commentary", app.session_state)
            self.assertIsNone(app.selectbox(key="insight_treemap_category_detail").value)
            self.assertNotEqual(app.get("vega_lite_chart")[0].proto.id, treemap.proto.id)
            self.assertIn(reply, app.get("popover")[0].chat_message[-1].text[0].value)
            self.assertTrue(app.button(key="insight_analyze").disabled)

            app.multiselect(key="insight_years").set_value([2025]).run()
            app.radio(key="insight_treemap_group").set_value("Centro di costo").run()
            app.button(key="insight_reset").click().run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertEqual(app.multiselect(key="insight_years").value, [2024, 2025, 2026])
            self.assertEqual(app.radio(key="insight_treemap_group").value, "Categoria CPV")

    def test_dashboard_tile_click_uses_scoped_figures_and_year_change_clears_them(self):
        outputs = iter([
            tool("find_coordination", {"kind": "shared_procedure", "filters": []}, "shared"),
            tool("summarize_lots", SUMMARY, "summary"),
            tool("find_coordination", {"kind": "similar", "filters": []}, "similar"),
            message(findings=[{"title": "Pubblicazioni per trimestre", "interpretation": "Esamina i trimestri più attivi.",
                               "chart": "line", "evidence_id": "risultato-2"},
                              {"title": "Acquisti simili", "interpretation": "Confronta le descrizioni.",
                               "chart": "bar", "evidence_id": "risultato-3"}], message=None),
            message(filters=[], description_terms=[], clarification=None),
            tool("read_displayed_plot", {"plot_id": "plot-1",
                                        "filters": [{"dimension": "quarter", "values": ["T1 2025", "T2 2025"]}],
                                        "offset": 0, "limit": 30}, "quarter-values"),
            tool("read_displayed_plot", {"plot_id": "plot-2", "filters": [], "offset": 0, "limit": 1}, "pair-values"),
            message(display="keep", findings=[], message="Confronto fra i primi due trimestri del 2025."),
            tool("summarize_lots", SUMMARY, "fresh-summary"),
            message(findings=[{"title": "Nuova analisi", "interpretation": "Esamina la frequenza.",
                               "chart": "line", "evidence_id": "risultato-1"}], message=None),
            message(filters=[], description_terms=[], clarification=None),
            message(display="keep", findings=[], message="Il grafico mostra i lotti distinti per trimestre."),
            message(filters=[], description_terms=[], clarification=None),
            message(display="keep", findings=[], message="Prima hai chiesto quale misura mostrava il grafico."),
        ])
        payloads = []
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
              patch("openai.OpenAI", side_effect=lambda **kw: mock_client(outputs, payloads, **kw))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()
            self.assertEqual(app.multiselect(key="insight_years").value, [2024, 2025, 2026])
            self.assertTrue(app.button(key="insight_analyze").disabled)
            popover, = app.get("popover")
            self.assertEqual(popover.proto.popover.label, "Assistente ANAC")
            self.assertEqual(popover.text_input(key="insight_prompt").label, "Chiedi dei lotti")
            category = "Informatica, ufficio e telecomunicazioni"
            widgets = app._tree.get_widget_states()
            selection = widgets.widgets.add(id=app.get("vega_lite_chart")[0].proto.id)
            selection.string_value = json.dumps({"selection": {"tile": [{"gruppo": category}]}})
            app._run(widgets)
            self.assertEqual(app.selectbox(key="insight_treemap_category_detail").value, category)
            app.button(key="insight_analyze").click().run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertFalse(app.error, list(app.error))
            def result_charts():
                return [chart for chart in app.get("vega_lite_chart")
                        if json.loads(chart.proto.spec).get("description") == "Pubblicazioni per trimestre"]

            chart, = result_charts()
            values = convert_arrow_bytes_to_pandas_df(chart.proto.data.data)
            self.assertEqual(sum(values["Lotti distinti"]), sum(lot.category == category for lot in read_procurement(SOURCE)))
            shared_output = json.loads(payloads[1]["input"][-1]["output"])
            self.assertIn("domanda esplicita", shared_output["error"])
            similarity = next(chart for chart in app.get("vega_lite_chart")
                              if json.loads(chart.proto.spec).get("description") == "Acquisti simili")
            self.assertEqual(json.loads(similarity.proto.spec)["mark"]["type"], "circle")
            self.assertTrue(any("CIG 1" in table.value for table in app.dataframe))
            log = next(table.value for table in app.dataframe if "Token input" in table.value)
            self.assertEqual(log.iloc[0][["Chiamate con consumi", "Token input", "Token output"]].tolist(),
                             ["4/4", 400, 44])
            def submit_question(prompt):
                app.text_input(key="insight_prompt").set_value(prompt)
                next(button for button in app.button if button.label == "Invia domanda").click().run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertFalse(app.error, list(app.error))

            submit_question("Confronta T1 e T2 2025 nel primo grafico e leggi anche il primo punto del secondo.")
            self.assertEqual(len(result_charts()), 1)
            user, reply = app.get("popover")[0].chat_message
            self.assertEqual((user.name, reply.name), ("user", "assistant"))
            self.assertIn("Confronta T1 e T2 2025", user.text[0].value)
            self.assertIn("Confronto fra i primi due trimestri", reply.text[0].value)
            app.run()
            self.assertEqual(app.get("popover")[0].chat_message[1].text[0].value, reply.text[0].value)
            quarter_data = json.loads(payloads[6]["input"][-1]["output"])
            displayed_quarters = values[values["Trimestre di pubblicazione"].isin(["T1 2025", "T2 2025"])]
            self.assertEqual(quarter_data["rows"], displayed_quarters[quarter_data["columns"]].values.tolist())
            pair_data = json.loads(payloads[7]["input"][-1]["output"])
            pair_values = convert_arrow_bytes_to_pandas_df(similarity.proto.data.data)
            self.assertEqual(pair_data["columns"], ["Giorni", "Similarità coseno"])
            self.assertEqual(pair_data["rows"], pair_values[pair_data["columns"]].head(1).values.tolist())
            self.assertEqual(pair_data["total_matching_rows"], len(pair_values))

            app.button(key="insight_analyze").click().run()
            self.assertFalse(result_charts())
            self.assertEqual(len(app.get("popover")[0].chat_message), 2)
            self.assertEqual(app.session_state["insight_result"].findings[0][0].title, "Nuova analisi")
            fresh_context = json.loads(payloads[8]["input"][0]["content"])
            self.assertEqual(fresh_context["displayed_plots"], [])
            self.assertEqual(len(fresh_context["chat_history"]), 1)

            submit_question("Quale misura mostra il grafico?")
            popover = app.get("popover")[0]
            self.assertEqual(len(popover.chat_message), 4)
            self.assertIn("lotti distinti per trimestre", popover.chat_message[-1].text[0].value)
            new_plot_context = json.loads(payloads[10]["input"][0]["content"])
            self.assertTrue(new_plot_context["chat_history"][0]["display_changed_since"])
            self.assertEqual(new_plot_context["display_change"], "Grafici aggiornati.")
            self.assertEqual(new_plot_context["displayed_plots"][0]["title"], "Nuova analisi")

            app.multiselect(key="insight_years").set_value([2025]).run()
            self.assertNotIn("insight_result", app.session_state)
            popover = app.get("popover")[0]
            self.assertEqual(len(popover.chat_message), 4)
            self.assertTrue(any("Filtri aggiornati" in caption.value for caption in popover.caption))
            submit_question("Cosa ti ho chiesto prima?")
            filtered_context = json.loads(payloads[12]["input"][0]["content"])
            self.assertEqual(filtered_context["displayed_plots"], [])
            self.assertTrue(all(turn["display_changed_since"] for turn in filtered_context["chat_history"]))
            self.assertEqual(filtered_context["chat_history"][-1]["question"], "Quale misura mostra il grafico?")
            self.assertIn("Prima hai chiesto", app.get("popover")[0].chat_message[-1].text[0].value)
