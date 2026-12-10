import json
import os
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import OpenAI
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

from anac_queries import AnacData, Query, QueryError, TopCostCenterTrend, aggregate_anac, rank_supplier_teams, trend_rows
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
        self.assertEqual(result("cost_center_count", ["quarter"]).rows, [(("2025-T1",), 1), (("2025-T3",), 2)])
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

    def test_supplier_team_ranking_counts_distinct_numbered_procedures(self):
        lots = {
            cig: lot(cig, "2025-01-03", "Centro Alfa", "100", procedure_id=procedure)
            for cig, procedure in [("A", "P1"), ("B", "P1"), ("C", ""), ("D", "P2"), ("E", "P3")]
        }
        data = AnacData(list(lots.values()), [], {}, {"1": "Alfa", "2": "Beta", "3": "Gamma"}, {
            ("1", "2"): ["A", "B", "C"], ("2", "1"): ["B"], ("2", "3"): ["D", "E"],
        })
        by_procedure = rank_supplier_teams(data, lots)
        self.assertEqual([(team.pair, team.procedure_count, team.lot_count) for team in by_procedure], [
            (("2", "3"), 2, 2), (("1", "2"), 1, 3),
        ])
        self.assertEqual(rank_supplier_teams(data, lots, "lot_count"), by_procedure[::-1])
        self.assertEqual(rank_supplier_teams(data, lots, awardees=("1",)), by_procedure[1:])

    def test_top_cost_center_trend_uses_one_leader_across_quarters(self):
        alfa = lot("A", "2025-01-03", "Centro Alfa", "160", "120")
        beta_first = lot("B", "2025-02-01", "Centro Beta", "100", "20")
        beta_second = lot("C", "2025-04-04", "Centro Beta", "90")
        data = AnacData([
            alfa, beta_first, beta_first, beta_second,
            lot("D", "2025-01-03", " ", "500"),
            lot("E", "2026-01-03", "Centro Alfa", "900"),
        ], [], {}, {})
        scope = {"year": ("2025",)}
        result = aggregate_anac(data, scope, TopCostCenterTrend(metric="lot_amount", filters=[]))
        self.assertEqual(result.cost_center, "Centro Beta")
        self.assertEqual(result.rows, [(("2025-T1",), Decimal(100)), (("2025-T2",), Decimal(90))])
        awards = aggregate_anac(data, scope, TopCostCenterTrend(metric="award_amount", filters=[]))
        self.assertEqual(awards.cost_center, "Centro Alfa")
        self.assertEqual(awards.rows, [(("2025-T1",), Decimal(120))])

    def test_procedure_lot_structure_uses_distinct_cigs_across_the_exports(self):
        single = lot("C", "2025-01-03", "Centro Alfa", "50", procedure_id="P2")
        data = AnacData([
            lot("A", "2025-01-03", "Centro Alfa", "100", procedure_id="P1"),
            single, single,
            lot("D", "2025-01-03", "Centro Alfa", "1000"),
            lot("E", "2025-04-04", "Centro Alfa", "25", procedure_id="P1"),
            lot("F", "2025-04-04", "Centro Alfa", "30", procedure_id="P3"),
        ], [lot("G", "2023-02-02", "Centro Beta", "900", procedure_id="P3")], {}, {})
        scope = {"cost_center": ("Centro Alfa",), "year": ("2025",)}
        structure = ["procedure_lot_structure"]
        values = Query(metric="lot_amount", group_by=structure, filters=[], top_n=None)
        amounts = aggregate_anac(data, scope, values)
        self.assertEqual(amounts.rows, [(("multi_lot",), Decimal(155)), (("single_lot",), Decimal(50))])
        self.assertEqual(amounts.lots_without_procedure, 1)

        counts = Query(metric="procedure_count", group_by=structure, filters=[], top_n=None)
        self.assertEqual(aggregate_anac(data, scope, counts).rows, [(("multi_lot",), 2), (("single_lot",), 1)])
        quarterly = counts.model_copy(update={"group_by": [*structure, "quarter"]})
        self.assertEqual(aggregate_anac(data, scope, quarterly).rows, [
            (("multi_lot", "2025-T1"), 1), (("multi_lot", "2025-T2"), 2), (("single_lot", "2025-T1"), 1),
        ])
        single_lots = Query(metric="lot_amount", group_by=[], top_n=None, filters=[
            {"dimension": "procedure_lot_structure", "values": ["Lotto unico"]},
        ])
        self.assertEqual(aggregate_anac(data, scope, single_lots).rows, [((), Decimal(50))])

    def test_analysis_prompts_render_supplier_teams_and_cost_centres(self):
        year_filter = [{"dimension": "year", "values": ["2025"]}]
        outputs = iter([
            tool("show_analysis", {"kind": "supplier_teams"}, "teams"),
            final(),
            tool("query_supplier_teams", {"sort_by": "procedure_count", "top_n": 3, "filters": year_filter}, "rank"),
            final(),
            tool("query_anac", {
                "metric": "cost_center_count", "group_by": ["quarter"], "top_n": None,
                "filters": [*year_filter, {"dimension": "procedure", "values": ["AFFIDAMENTO DIRETTO"]},
                            {"dimension": "outcome", "values": ["AGGIUDICATA"]}],
            }, "count"),
            tool("apply_chart", {"chart_id": "analisi", "query_id": "q1", "kind": "bar"}, "chart"),
            final(),
            tool("query_top_cost_center_trend", {"metric": "lot_amount", "filters": year_filter}, "top-center"),
            tool("apply_chart", {"chart_id": "analisi", "query_id": "q1", "kind": "line"}, "trend"),
            final(),
            tool("apply_chart", {"chart_id": "analisi", "query_id": None, "kind": "table"}, "as-table"),
            final(),
            tool("query_anac", {
                "metric": "lot_amount", "group_by": ["procedure_lot_structure"], "top_n": None,
                "filters": [{"dimension": "cost_center", "values": ["direzione politiche sociali comune di genova"]}],
            }, "procedure-structure"),
            tool("apply_chart", {"chart_id": "analisi", "query_id": "q1", "kind": "bar"}, "procedure-chart"),
            final(),
            tool("apply_overlay", {
                "chart_id": "analisi", "query_id": None, "count_metric": "lot_count", "amount_metric": "lot_amount",
            }, "overlay"),
            final(),
            tool("apply_chart", {"chart_id": "analisi", "query_id": None, "kind": "table"}, "overlay-table"),
            final(),
        ])
        payloads = []

        def respond(request):
            payloads.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_anac", "object": "response", "model": "gpt-6-luna",
                "created_at": 1, "status": "completed", "output": [next(outputs)],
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

            submit("Mostrami i fornitori che vincono insieme")
            self.assertTrue(app.selectbox(key="anac_analysis_pair").options)
            submit("Mostrami le prime tre coppie per procedure vinte insieme nel 2025")
            ranking = next(item.value for item in app.dataframe if "Procedure distinte" in item.value)
            self.assertEqual(len(ranking), 3)
            self.assertTrue(ranking["Procedure distinte"].is_monotonic_decreasing)
            self.assertEqual(app.sidebar.multiselect(key="anac_year").value, [2026])
            self.assertEqual(json.loads(payloads[3]["input"][-1]["output"]), {
                "status": "ok", "chart_id": "analisi", "rows": 3,
            })
            submit("Conta per trimestre i centri di costo con affidamenti diretti aggiudicati nel 2025")
            chart = json.loads(app.get("vega_lite_chart")[0].proto.spec)
            bars, labels = chart["layer"]
            self.assertEqual(bars["mark"]["type"], "bar")
            self.assertGreaterEqual(chart["height"], 250)
            self.assertEqual(bars["encoding"]["x"]["sort"], [f"T{quarter} 2025" for quarter in range(1, 5)])
            self.assertEqual(bars["encoding"]["x"]["axis"]["labelAngle"], 0)
            self.assertEqual(bars["encoding"]["y"]["axis"]["tickMinStep"], 1)
            self.assertEqual(labels["encoding"]["text"]["field"], bars["encoding"]["y"]["field"])
            self.assertIsNone(app.session_state.anac_layout.supplier_team_query)
            submit("Mostra l’andamento trimestrale del centro di costo con la spesa più alta nel 2025")
            caption = next(
                item.value for item in app.caption if item.value.startswith("Centro di costo con il totale più alto · ")
            )
            center = caption.split(" · ", 1)[1]
            self.assertTrue(center)
            self.assertTrue(any(chart.key != "anac_treemap_category" for chart in app.get("vega_lite_chart")))
            submit("Mostralo come tabella")
            self.assertIn(caption, [item.value for item in app.caption])
            self.assertTrue(any("Valore dei lotti (€)" in item.value for item in app.dataframe))
            self.assertTrue(all(center not in json.dumps(payload["input"], ensure_ascii=False) for payload in payloads))

            app.sidebar.multiselect(key="anac_year").set_value([]).run()
            submit("Puoi farmi una comparazione tra il valore cumulativo delle procedure multilotto e a lotto singolo "
                   "per il CDC Direzione Politiche Sociali Comune di Genova?")
            procedure_chart = app.get("vega_lite_chart")[0].proto
            self.assertEqual(json.loads(procedure_chart.spec)["height"], 240)
            rows = convert_arrow_bytes_to_pandas_df(procedure_chart.data.data)
            self.assertEqual(rows["Struttura della procedura"].tolist(), ["Multilotto", "Lotto unico"])
            self.assertTrue(any(
                item.value == "Centro di costo · DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA" for item in app.caption
            ))
            submit("Sovrapponi numero e valore dei lotti nello stesso grafico")
            overlay = app.get("vega_lite_chart")[0].proto
            overlay_spec = json.loads(overlay.spec)
            self.assertEqual(overlay_spec["resolve"]["scale"]["y"], "independent")
            bars, points = overlay_spec["layer"]
            self.assertEqual(bars["encoding"]["y"]["field"], "Lotti distinti")
            self.assertEqual(points["encoding"]["y"]["field"], "Valore dei lotti (€)")
            self.assertEqual(points["encoding"]["y"]["axis"]["orient"], "right")
            overlay_rows = convert_arrow_bytes_to_pandas_df(overlay.data.data)
            self.assertEqual(overlay_rows["Valore dei lotti (€)"].tolist(), rows["Valore dei lotti (€)"].tolist())
            self.assertEqual(overlay_rows["Struttura della procedura"].tolist(), ["Multilotto", "Lotto unico"])
            self.assertGreater(min(overlay_rows["Lotti distinti"]), 0)
            submit("Mostralo come tabella")
            self.assertTrue(any({"Lotti distinti", "Valore dei lotti (€)"}.issubset(item.value) for item in app.dataframe))

    def test_default_tab_and_missing_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        self.assertEqual(app.session_state.active_view, "Appalti ANAC")
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Appalti ANAC", "Analisi ANAC", "Frequenza acquisti"])
        self.assertTrue(app.text_input(key="anac_prompt").disabled)
        self.assertEqual(len(app.get("bidi_component")), 1)
        self.assertFalse(app.exception, list(app.exception))

    def test_analysis_slot_links_heatmap_and_suppliers_to_the_main_network(self):
        layout = Layout()
        data = AnacData([], [], {}, {})
        self.assertEqual(
            execute_tool("show_analysis", '{"kind":"frequency_heatmap"}', 1, data, {}, layout, {}),
            {"status": "ok", "chart_id": "analisi"},
        )
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        self.assertEqual([chart.key for chart in app.get("vega_lite_chart")], ["anac_treemap_category"])
        app.session_state["anac_layout"] = layout
        app.run()
        self.assertFalse(app.exception, list(app.exception))
        heatmap = app.get("vega_lite_chart")[0]
        self.assertLess(
            list(app).index(app.get("bidi_component")[0]), list(app).index(heatmap),
        )
        self.assertLess(list(app).index(heatmap), list(app).index(app.get("vega_lite_chart")[1]))
        center = "DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA"
        widgets = app._tree.get_widget_states()
        selection = widgets.widgets.add(id=heatmap.proto.id)
        selection.string_value = json.dumps({
            "selection": {"heatmap_cell": [{"centro": center, "periodo": "2025-T4"}]},
        })
        app._run(widgets)
        self.assertFalse(app.exception, list(app.exception))
        graph = json.loads(app.get("bidi_component")[0].proto.json)
        self.assertEqual(len(graph["analysisFocus"]), 1)
        self.assertEqual(graph["centers"][graph["analysisFocus"][0]["index"]]["name"], center)
        suppliers = next(widget for widget in app.multiselect if widget.label == "Aggiudicatari da evidenziare")
        providers = suppliers.options[:2]
        self.assertEqual(len(providers), 2)
        selected_ids = [
            node["key"] for node in graph["suppliers"] if node["name"] in providers
        ]
        self.assertEqual(len(selected_ids), 2)
        suppliers.set_value(selected_ids).run()
        graph = json.loads(app.get("bidi_component")[0].proto.json)
        self.assertEqual(
            {graph["suppliers"][node["index"]]["key"] for node in graph["analysisFocus"] if node["kind"] == "supplier"},
            set(selected_ids),
        )

        data = AnacData([lot("A", "2025-01-03", center, "100")], [], {}, {})
        queries = {}
        execute_tool("query_anac", json.dumps({
            "metric": "lot_count", "group_by": ["quarter"],
            "filters": [{"dimension": "cost_center", "values": [center]}], "top_n": None,
        }), 2, data, {}, layout, queries)
        execute_tool("apply_chart", '{"chart_id":"analisi","query_id":"q2","kind":"line"}', 3, data, {}, layout, queries)
        app.run()
        self.assertIsNone(layout.analysis)
        self.assertFalse(app.exception, list(app.exception))
        graph = json.loads(app.get("bidi_component")[0].proto.json)
        self.assertEqual(graph["centers"][graph["analysisFocus"][0]["index"]]["name"], center)

        execute_tool("show_analysis", '{"kind":null}', 4, data, {}, layout, {})
        app.run()
        self.assertEqual([chart.key for chart in app.get("vega_lite_chart")], ["anac_treemap_category"])
        self.assertNotIn("analysisFocus", json.loads(app.get("bidi_component")[0].proto.json))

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
            self.assertEqual(len(app.get("vega_lite_chart")), 2)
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
            self.assertEqual(len(app.get("vega_lite_chart")), 2)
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
