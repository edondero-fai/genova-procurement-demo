import json
import os
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import OpenAI
from streamlit.testing.v1 import AppTest

from anac_queries import AnacData, Query, QueryError, aggregate_anac, trend_rows
from dashboard_agents.anac.tools import Layout, execute_tool
from procurement import ProcurementLot
from procurement_network import (
    NetworkDetails, NetworkFocus, NetworkSelection, NetworkView, awardee_counts, category_amounts,
    detail_totals, network_data, selected_network_lots,
)

ROOT = Path(__file__).resolve().parents[1]


def lot(cig, date, center, amount, award=None, procedure_id=""):
    return ProcurementLot(
        cig, date, int(date[:4]), "OGGETTO PRIVATO", "LAVORI", "AFFIDAMENTO DIRETTO", center,
        "45200000-9", "Lavori", "AGGIUDICATA", Decimal(amount),
        Decimal(award) if award is not None else None, procedure_id,
    )


def tool(name, arguments, call_id):
    return {
        "type": "function_call", "name": name, "arguments": json.dumps(arguments),
        "call_id": call_id, "id": f"fc_{call_id}", "status": "completed",
    }


def final(status="done", message=None):
    return {"type": "message", "id": "msg", "status": "completed", "role": "assistant", "content": [
        {"type": "output_text", "text": json.dumps({"status": status, "message": message}), "annotations": []},
    ]}


class AnacAssistantTests(unittest.TestCase):
    def test_local_aggregate_grain_scope_and_coverage(self):
        data = AnacData(
            [lot("A", "2025-01-03", "Centro Alfa", "100", "80", "P1"),
             lot("B", "2025-07-12", "Centro Alfa", "200", procedure_id="P1"),
             lot("C", "2025-07-12", "Centro Beta", "300", "0")],
            [lot("D", "2023-04-04", "Centro Alfa", "400")],
            {"A": {"123", "456"}, "B": {"123"}}, {"123": "Fornitore A", "456": "Fornitore B"},
        )

        def result(metric, group_by=(), filters=(), scope=None, top_n=None):
            query = Query(metric=metric, group_by=list(group_by), filters=list(filters), top_n=top_n)
            return aggregate_anac(data, scope or {}, query)

        self.assertEqual(result("lot_amount").rows, [((), Decimal(600))])
        self.assertEqual(result("procedure_count").rows, [((), 1)])
        self.assertEqual(result("awardee_count").rows, [((), 2)])
        self.assertEqual(result("lot_count", ["awardee"], top_n=1).rows, [(("Fornitore A",), 2)])
        with self.assertRaisesRegex(QueryError, "per lotto"):
            result("award_amount", ["awardee"])
        self.assertEqual(result("award_amount", ["quarter"]).rows, [
            (("2025-T1",), Decimal(80)), (("2025-T3",), Decimal(0)),
        ])
        quarterly = Query(metric="award_amount", group_by=["quarter"], filters=[], top_n=None)
        self.assertEqual(trend_rows(aggregate_anac(data, {}, quarterly), quarterly), [
            (("2025-T1",), Decimal(80)), (("2025-T2",), None), (("2025-T3",), Decimal(0)),
        ])
        self.assertEqual(result("award_amount").missing, 1)
        history = result("award_amount", ["year"], [{"dimension": "year", "values": ["2023"]}],
                         {"quarter": ("2025-T1",), "cost_center": ("Centro Alfa",)})
        self.assertEqual(history.rows, [(("2023",), None)])
        self.assertTrue(history.historical)
        self.assertFalse(history.has_values)
        with self.assertRaisesRegex(QueryError, "ambiguo"):
            result("lot_count", filters=[{"dimension": "cost_center", "values": ["centro"]}])
        self.assertFalse(result("lot_count", scope={"cost_center": ("Nessun centro",)}).has_values)

    def test_default_tab_and_missing_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        self.assertEqual(app.session_state.active_view, "Appalti ANAC")
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Appalti ANAC", "Analisi ANAC", "Frequenza acquisti"])
        self.assertTrue(app.text_input(key="anac_prompt").disabled)
        self.assertEqual(len(app.get("bidi_component")), 1)
        self.assertFalse(app.exception, list(app.exception))

    def test_network_center_links_are_based_on_shared_lots(self):
        alfa = lot("A", "2025-01-03", "Centro Alfa", "100")
        beta = lot("B", "2025-07-12", "Centro Beta", "200")
        lots = [alfa, beta]
        links = {"A": {"123"}, "B": {"456"}}
        names = {"123": "Fornitore A", "456": "Fornitore B"}
        measure = "lot_amount"
        def build_graph(awardee_links="all"):
            return network_data(
                category_amounts(lots, measure, str), awardee_counts(lots, links, None), names, measure,
                [("T1", category_amounts([alfa], measure, str), awardee_counts([alfa], links, None), {})],
                details=NetworkDetails(NetworkView(True, NetworkFocus("awardee", "123", "highlight"), awardee_links),
                                       lots, links, None, [(2025, 1)]),
            )

        graph = build_graph()
        supplier_edges = [
            (graph["centers"][edge["center"]]["name"], graph["suppliers"][edge["target"]]["name"],
             graph["timeline"][0]["centerEdges"][index])
            for index, edge in enumerate(graph["centerEdges"]) if edge["kind"] == "supplier"
        ]
        self.assertEqual(supplier_edges, [("Centro Alfa", "Fornitore A", 1), ("Centro Beta", "Fornitore B", 0)])
        self.assertEqual(graph["suppliers"][graph["focus"]["index"]]["name"], "Fornitore A")
        for mode, expected_edges in (("category_only", graph["edges"]), ("none", [])):
            with self.subTest(mode=mode):
                reduced = build_graph(mode)
                self.assertEqual(reduced["suppliers"], graph["suppliers"])
                self.assertEqual(reduced["edges"], expected_edges)
                self.assertEqual([edge["kind"] for edge in reduced["centerEdges"]], ["category", "category"])
                self.assertEqual(reduced["timeline"][0]["centerEdges"], [1, 0])
                self.assertEqual(len(reduced["timeline"][0]["edges"]), len(expected_edges))

    def test_demo_tool_cycle_and_atomic_failure(self):
        ranking = {"metric": "lot_amount", "group_by": ["cost_center"],
                   "filters": [{"dimension": "year", "values": ["2025"]}], "top_n": 5}
        trend = {"metric": "award_amount", "group_by": ["quarter"], "filters": [], "top_n": None}
        outputs = iter([
            tool("query_anac", ranking, "rank"),
            tool("apply_chart", {"chart_id": None, "query_id": "q1", "kind": "bar"}, "add"),
            final(),
            tool("apply_chart", {"chart_id": "grafico-1", "query_id": None, "kind": "table"}, "edit"),
            final(),
            tool("query_anac", trend, "trend"),
            tool("apply_chart", {"chart_id": "rete", "query_id": "q1", "kind": "line"}, "replace"),
            final(),
            tool("set_network", {"measure": "award_amount"}, "restore"),
            final(),
            tool("set_network", {"measure": "lot_amount"}, "failed"),
            None,
            tool("update_network", {
                "show_cost_centers": None, "clear_focus": False, "awardee_links": None,
                "focus": {"kind": "cost_center", "mode": "highlight", "name": "Direzione di Area Politiche Culturali"},
            }, "highlight"),
            final(),
            tool("update_network", {
                "show_cost_centers": None, "clear_focus": False, "awardee_links": "category_only", "focus": None,
            }, "declutter"),
            final(),
            tool("update_network", {
                "show_cost_centers": None, "clear_focus": False, "awardee_links": None,
                "focus": {"kind": None, "mode": "filter", "name": None},
            }, "filter"),
            final(),
            tool("update_network", {
                "show_cost_centers": None, "clear_focus": False, "awardee_links": None,
                "focus": {"kind": "category", "mode": "filter", "name": "Cultura e sport"},
            }, "category"),
            final(),
            tool("update_network", {
                "show_cost_centers": None, "clear_focus": True, "awardee_links": None, "focus": None,
            }, "clear"),
            final(),
            final(status="invalid"),
        ])
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            output = next(outputs)
            if output is None:
                return httpx.Response(500, json={"error": {"message": "Test failure"}})
            return httpx.Response(200, json={
                "id": "resp_anac", "object": "response", "model": "gpt-6-luna",
                "created_at": 1, "status": "completed", "output": [output],
                "usage": {
                    "input_tokens": 1000, "output_tokens": 80, "total_tokens": 1080,
                    "input_tokens_details": {
                        "cached_tokens": 400, "cache_write_tokens": 300,
                        "cache_write_tokens_details": {"ttl_30m_tokens": 200, "ttl_12h_tokens": 100},
                    },
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            })

        def make_client(**kwargs):
            return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "ANAC_USAGE_DB": f"{directory}/usage.sqlite3"}),
            patch("openai.OpenAI", side_effect=make_client),
        ):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            app.sidebar.multiselect(key="anac_year").set_value([2026]).run()

            def submit(prompt):
                app.text_input(key="anac_prompt").set_value(prompt)
                next(button for button in app.button if button.label == "Aggiorna vista").click().run()
                self.assertFalse(app.exception, list(app.exception))

            def usage_table():
                return next(item.value for item in app.dataframe if "Costo stimato (USD)" in item.value)

            submit("Mostra i primi cinque centri di costo per valore dei lotti nel 2025")
            first = usage_table().iloc[0]
            self.assertEqual(first["Chiamate con consumi"], "3/3")
            self.assertEqual(first["Token input"], 3000)
            self.assertEqual(first["Token da cache"], 1200)
            self.assertEqual(first["Token output"], 240)
            self.assertAlmostEqual(first["Costo stimato (USD)"], 0.000372)
            self.assertEqual(len(app.get("vega_lite_chart")), 1)
            self.assertEqual(len(app.get("bidi_component")), 1)
            self.assertEqual(app.sidebar.multiselect(key="anac_year").value, [2026])
            self.assertTrue(any("Anno di pubblicazione · 2025" in caption.value for caption in app.caption))

            app.session_state["active_view"] = "Spesa pro capite"
            app.run()
            app.session_state["active_view"] = "Appalti ANAC"
            app.run()
            submit("Mostralo come tabella")
            table = next(item.value for item in app.dataframe if "Valore dei lotti (€)" in item.value)
            self.assertEqual(len(table), 5)
            self.assertTrue(table["Valore dei lotti (€)"].is_monotonic_decreasing)
            self.assertEqual(len(app.session_state.anac_layout.charts), 1)

            submit("Sostituisci la rete con l’andamento trimestrale delle aggiudicazioni")
            self.assertFalse(app.get("bidi_component"))
            self.assertEqual(len(app.get("vega_lite_chart")), 1)
            submit("Ripristina la rete con il valore delle aggiudicazioni")
            self.assertEqual(len(app.get("bidi_component")), 1)
            self.assertEqual(app.session_state.anac_layout.network_measure, "award_amount")
            submit("Passa al valore dei lotti")
            self.assertTrue(any("non disponibile" in item.value for item in app.error))
            failed = usage_table().iloc[0]
            self.assertEqual(failed["Chiamate con consumi"], "1/2")
            self.assertEqual(failed["Esito"], "Interrotta")
            self.assertAlmostEqual(failed["Costo stimato (USD)"], 0.000124)
            self.assertEqual(app.session_state.anac_layout.network_measure, "award_amount")
            submit("Evidenzia la Direzione di Area Politiche Culturali")
            graph = json.loads(app.get("bidi_component")[0].proto.json)
            self.assertGreater(len(graph["centers"]), 1)
            self.assertEqual(graph["focus"]["kind"], "center")
            self.assertEqual(graph["centers"][graph["focus"]["index"]]["name"], "DIREZIONE DI AREA POLITICHE CULTURALI")
            total_lots = app.metric[0].value
            submit("Nascondi i collegamenti diretti agli aggiudicatari")
            reduced = json.loads(app.get("bidi_component")[0].proto.json)
            self.assertEqual(reduced["focus"], graph["focus"])
            self.assertEqual(reduced["edges"], graph["edges"])
            self.assertTrue(all(edge["kind"] == "category" for edge in reduced["centerEdges"]))
            submit("Filtra la rete su quel centro")
            graph = json.loads(app.get("bidi_component")[0].proto.json)
            self.assertEqual([row["name"] for row in graph["centers"]], ["DIREZIONE DI AREA POLITICHE CULTURALI"])
            self.assertGreater(len(graph["centerEdges"]), 0)
            self.assertTrue(all(edge["kind"] == "category" for edge in graph["centerEdges"]))
            self.assertEqual(app.metric[0].value, total_lots)
            self.assertIsNone(app.sidebar.selectbox(key="anac_center").value)
            submit("Filtra invece la rete su Cultura e sport")
            graph = json.loads(app.get("bidi_component")[0].proto.json)
            self.assertEqual([row["category"] for row in graph["categories"]], ["Cultura e sport"])
            self.assertGreater(len(graph["centers"]), 1)
            self.assertEqual(app.metric[0].value, total_lots)
            self.assertEqual(app.sidebar.multiselect(key="anac_category").value, [])
            submit("Rimuovi il filtro della rete")
            graph = json.loads(app.get("bidi_component")[0].proto.json)
            self.assertGreater(len(graph["categories"]), 1)
            submit("Verifica una risposta non valida")
            invalid = usage_table().iloc[0]
            self.assertEqual(invalid["Chiamate con consumi"], "1/1")
            self.assertEqual(invalid["Esito"], "Interrotta")
            app.button(key="anac_reset").click().run()
            self.assertNotIn("anac_layout", app.session_state)
            self.assertEqual(len(app.get("bidi_component")), 1)
            reopened = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            self.assertEqual(len(next(item.value for item in reopened.dataframe
                                      if "Costo stimato (USD)" in item.value)), 11)
            self.assertTrue(any("$0,002728" in item.value for item in reopened.markdown))

        self.assertTrue(all(payload["model"] == "gpt-6-luna" and payload["store"] is False for payload in requests))
        statuses = [
            json.loads(item["output"]) for payload in requests for item in payload["input"]
            if item.get("type") == "function_call_output"
        ]
        shapes = [status for status in statuses if "query_id" in status]
        self.assertTrue(shapes)
        self.assertTrue(all(set(shape) == {"status", "query_id", "rows", "cardinalities", "truncated"} for shape in shapes))
        self.assertEqual(json.loads(requests[3]["input"][0]["content"])["layout"]["last_edited"], "grafico-1")
        ranking_names = table["Centro di costo"].tolist()
        for payload in requests:
            serialized = json.dumps(payload["input"], ensure_ascii=False)
            self.assertTrue(all(name not in serialized for name in ranking_names))

    def test_selected_awardee_detail_edits_and_distinct_totals(self):
        alfa = lot("A", "2025-01-03", "Centro Alfa", "100")
        beta = lot("B", "2025-01-04", "Centro Beta", "300")
        other = lot("C", "2025-01-05", "Centro Beta", "900")
        links = {"A": {"123", "456"}, "B": {"123"}, "C": {"456"}}
        data = AnacData([alfa, alfa, beta, other], [], links, {"123": "Fornitore A", "456": "Fornitore B"})
        selection = NetworkSelection("awardee", "123")
        layout = Layout()
        arguments = {
            "series": [{"metric": "lot_count", "kind": "bar"}, {"metric": "lot_amount", "kind": "line"}],
            "from_quarter": "2025-T1", "through_quarter": "2025-T1",
        }

        def update(arguments, node=selection):
            return execute_tool("update_network_detail", json.dumps(arguments), 1, data, {}, layout, {},
                                node, [(2025, 1), (2025, 2)])

        with self.assertRaisesRegex(QueryError, "Seleziona una bolla"):
            update(arguments, None)
        self.assertEqual(update(arguments), {"status": "ok", "chart_id": "dettaglio-rete"})
        detail = layout.network_detail
        self.assertTrue(detail.includes((2025, 1)))
        self.assertFalse(detail.includes((2025, 2)))
        with self.assertRaisesRegex(QueryError, "intervallo di trimestri"):
            update({**arguments, "from_quarter": "2025-T2"})
        self.assertIs(layout.network_detail, detail)
        self.assertEqual(layout.context(selection)["network_detail_selection"], "awardee")
        self.assertNotIn(selection.key, json.dumps(layout.context(selection)))
        selected = selected_network_lots(data.modern, links, None, layout.network_view, selection)
        self.assertEqual(detail_totals(selected), {(2025, 1): {"lot_count": 2, "lot_amount": Decimal(400)}})
        update({**arguments, "series": []})
        self.assertIsNone(layout.network_detail)


if __name__ == "__main__":
    unittest.main()
