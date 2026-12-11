import json
import os
import unittest
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

from app import ANAC_FILE, HISTORICAL_CIG_FILE, italian_number, open_anac_heatmap_cell
from procurement import read_awardees, read_procurement
from procurement_network import network_data

ROOT = Path(__file__).resolve().parents[1]


class ProcurementNetworkTests(unittest.TestCase):
    def test_area_is_proportional_and_suppliers_are_shared_across_categories(self):
        categories = [
            {"category": "Servizi", "amount": 100, "amount_label": "€ 100", "lots": 3, "reported": 3},
            {"category": "Forniture", "amount": 25, "amount_label": "€ 25", "lots": 3, "reported": 3},
        ]
        counts = Counter({("Servizi", "A"): 2, ("Forniture", "A"): 3, ("Servizi", "B"): 1})
        graph = network_data(categories, counts, {"A": "Fornitore A", "B": "Fornitore B"}, "Valore")
        edges, suppliers, category_marks = graph["edges"], graph["suppliers"], graph["categories"]
        self.assertEqual(len(edges), 3)
        self.assertEqual(len(suppliers), 2)
        by_name = {row["name"]: row for row in suppliers}
        self.assertEqual(by_name["Fornitore A"]["wins"], 5)
        self.assertEqual(by_name["Fornitore A"]["area"], 5 * by_name["Fornitore B"]["area"])
        self.assertEqual(category_marks[0]["area"], 4 * category_marks[1]["area"])


class DashboardTests(unittest.TestCase):
    def test_expense_treemap_uses_filtered_totals_and_opposite_dimension_for_details(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        original_nodes = json.loads(app.get("bidi_component")[0].proto.json)["categories"]
        original_colors = {node["category"]: node["color"] for node in original_nodes}
        app.sidebar.multiselect(key="anac_year").set_value([2025]).run()
        lots = [
            lot for lot in read_procurement(ROOT / "datasets" / "ANAC_Comune_di_Genova_2024-2026.csv")
            if lot.publication_year == 2025
        ]

        def click_tile(chart, group):
            widgets = app._tree.get_widget_states()
            selection = widgets.widgets.add(id=chart.proto.id)
            selection.string_value = json.dumps({"selection": {"tile": [{"gruppo": group}]}})
            app._run(widgets)
            self.assertFalse(app.exception, list(app.exception))
            return next(table.value for table in app.dataframe if "Quota" in table.value)

        chart = app.get("vega_lite_chart")[0]
        self.assertLess(list(app).index(app.get("bidi_component")[0]), list(app).index(chart))
        scale = json.loads(chart.proto.spec)["layer"][0]["encoding"]["color"]["scale"]
        chart_colors = dict(zip(scale["domain"], scale["range"], strict=True))
        nodes = json.loads(app.get("bidi_component")[0].proto.json)["categories"]
        for node in nodes:
            category = node["category"]
            self.assertEqual(node["color"], chart_colors[category])
            self.assertEqual(node["color"], original_colors[category])
        tiles = convert_arrow_bytes_to_pandas_df(chart.proto.data.data)
        areas = ((tiles.x1 - tiles.x0) * (tiles.y1 - tiles.y0)).tolist()
        values = Counter()
        for lot in lots:
            values[lot.category] += lot.lot_amount
        for group, area in zip(tiles.gruppo, areas):
            self.assertAlmostEqual(area, float(values[group] / sum(values.values())))
        self.assertAlmostEqual(sum(areas), 1)

        category = tiles.iloc[0].gruppo
        details = click_tile(chart, category)
        self.assertIn("Centro di costo", details)
        self.assertAlmostEqual(details["Importo (€)"].sum(), float(values[category]))
        self.assertAlmostEqual(details["Quota"].sum(), 1)
        picker = app.selectbox(key="anac_treemap_category_detail")
        self.assertEqual(picker.value, category)
        picker.set_value(tiles.iloc[1].gruppo).run()
        chart = app.get("vega_lite_chart")[0]
        self.assertAlmostEqual(click_tile(chart, category)["Importo (€)"].sum(), float(values[category]))

        app.radio(key="anac_treemap_group").set_value("Centro di costo").run()
        app.sidebar.radio(key="anac_measure").set_value("award_amount").run()
        chart = app.get("vega_lite_chart")[0]
        center = convert_arrow_bytes_to_pandas_df(chart.proto.data.data).iloc[0].gruppo
        details = click_tile(chart, center)
        expected = Counter()
        for lot in lots:
            if lot.cost_center == center and lot.award_amount is not None:
                expected[lot.category] += lot.award_amount
        self.assertEqual(
            details.set_index("Categoria CPV")["Importo (€)"].to_dict(),
            {category: float(amount) for category, amount in expected.items()},
        )

        app.sidebar.multiselect(key="anac_year").set_value([2023]).run()
        self.assertFalse(app.get("vega_lite_chart"))
        self.assertTrue(any("Nessun importo positivo" in info.value for info in app.info))

    def test_frequency_heatmap_and_procurement_share_lot_scope(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Frequenza acquisti"
        app.run()
        center = "DIREZIONE DI AREA POLITICHE CULTURALI"
        app.sidebar.selectbox(key="frequency_cpv").set_value("22113000-5").run()
        heatmap = app.get("vega_lite_chart")[1].proto
        self.assertEqual(list(heatmap.selection_mode), ["heatmap_cell"])
        cells = convert_arrow_bytes_to_pandas_df(heatmap.data.data)
        selected = cells.loc[(cells["centro"] == center) & (cells["periodo"] == "2025-T4")].iloc[0]
        self.assertEqual((selected["procedure"], selected["lotti"]), (5, 5))

        state = {"frequency_heatmap": {"selection": {"heatmap_cell": [{"centro": center, "periodo": "2025-T4"}]}}}
        with patch("app.st.session_state", state):
            open_anac_heatmap_cell(["Cultura e sport"], "22113000-5", True)
        for key, value in state.items():
            if key != "frequency_heatmap":
                app.session_state[key] = value
        app.run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.metric[0].value, "5")
        self.assertEqual(app.sidebar.multiselect(key="anac_category").value, ["Cultura e sport"])
        self.assertTrue(app.sidebar.checkbox(key="anac_awarded").value)
        lot_details = next(table.value for table in app.dataframe if "Codice CPV" in table.value)
        self.assertEqual(set(lot_details["Codice CPV"]), {"22113000-5"})
        self.assertEqual(len(lot_details), 5)

        app.session_state["anac_period"] = "2023-T1"
        app.session_state["anac_center"] = "DIREZIONE FACILITY MANAGEMENT- SETTORE MANUTENZIONI"
        app.session_state["anac_cpv"] = None
        app.session_state["anac_category"] = []
        app.session_state["anac_awarded"] = False
        app.run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.metric[0].value, "43")
        self.assertEqual(len([table for table in app.dataframe if "Codice CPV" in table.value]), 1)
        self.assertTrue(any("2023" in caption.value and "aggiudicatari" in caption.value for caption in app.caption))

    def test_supply_comparison_lists_candidates_by_cost_center(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Frequenza acquisti"
        app.run()
        app.radio(key="frequency_view").set_value("Confronto fornitori").run()
        self.assertFalse(app.exception, list(app.exception))
        heatmap = app.get("vega_lite_chart")[0].proto
        self.assertEqual(list(heatmap.selection_mode), ["overlap"])
        plotted = convert_arrow_bytes_to_pandas_df(heatmap.data.data)
        books = plotted.loc[(plotted["cpv"] == "22113000") & (plotted["periodo"] == "2025-T4")].iloc[0]
        self.assertEqual((books["fornitori"], books["lotti"], books["casi"]), (7, 8, 3))
        cases = app.dataframe[0].value
        self.assertEqual(len(cases), 52)
        self.assertEqual(cases.iloc[0]["Corrispondenza migliore"], "Stesso titolo")
        self.assertEqual(cases.iloc[0]["Fornitori"], 5)
        self.assertIn(" / ", " ".join(cases["Centro di costo"]))
        self.assertEqual(set(app.dataframe[1].value["CIG"]), {
            "B959132000", "B9595B377A", "B973F01074", "B9743A2258", "B9744E08C2",
        })

        app.sidebar.radio(key="supply_match_date").set_value("Aggiudicazione").run()
        app.sidebar.selectbox(key="supply_match_period").set_value((2025, 2)).run()
        app.sidebar.selectbox(key="supply_match_center").set_value(
            "DIREZIONE DI AREA INFRASTRUTTURE OO.PP. - MANUTENZIONE E VERDE PUBBLICO",
        ).run()
        app.sidebar.multiselect(key="supply_match_level").set_value(["Titoli simili"]).run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.dataframe[0].value["Coppie di lotti"].tolist(), [1])
        self.assertEqual(set(app.dataframe[1].value["CIG"]), {"B6C293199A", "B6CA2D0705"})

        app.sidebar.radio(key="supply_match_date").set_value("Pubblicazione").run()
        app.sidebar.selectbox(key="supply_match_period").set_value(None)
        app.sidebar.selectbox(key="supply_match_center").set_value(None)
        app.sidebar.multiselect(key="supply_match_level").set_value([])
        app.sidebar.radio(key="supply_match_type").set_value("SERVIZI").run()
        app.sidebar.selectbox(key="supply_match_cpv").set_value("90910000").run()
        self.assertFalse(app.exception, list(app.exception))
        plotted = convert_arrow_bytes_to_pandas_df(app.get("vega_lite_chart")[0].proto.data.data)
        self.assertEqual(set(plotted["cpv"]), {"90910000"})
        cleaning = plotted.loc[plotted["periodo"] == "2026-T3"].iloc[0]
        self.assertEqual((cleaning["fornitori"], cleaning["lotti"], cleaning["casi"]), (4, 6, 4))

    def test_purchase_frequency_uses_anac_history_and_smartcig(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Frequenza acquisti"
        app.run()
        self.assertFalse(app.exception, list(app.exception))
        total = len({lot.cig for path in (ANAC_FILE, HISTORICAL_CIG_FILE) for lot in read_procurement(path)})
        self.assertEqual(app.metric[1].value, italian_number(total))
        self.assertEqual(app.metric[2].value, "16 / 16")

        app.sidebar.multiselect(key="frequency_year").set_value([2023]).run()
        self.assertEqual([metric.value for metric in app.metric], ["933", "1.004", "4 / 4"])
        app.sidebar.checkbox(key="frequency_awarded").check().run()
        self.assertEqual([metric.value for metric in app.metric], ["641", "690", "4 / 4"])

        app.radio(key="frequency_view").set_value("SmartCIG 2023").run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.metric[0].value, "3.489")
        app.text_input(key="smartcig_search").set_value("fornitura carta fotocopie 2023").run()
        self.assertEqual(app.metric[0].value, "1")
        self.assertEqual(app.dataframe[0].value["CIG"].tolist(), ["Z883C996DE"])

    def test_pilot_partitions_purchase_events_from_frameworks_and_links_details(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Frequenza acquisti"
        app.run()
        app.radio(key="frequency_view").set_value("Dettaglio pilota").run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertFalse(app.error, list(app.error))
        self.assertEqual({metric.label: metric.value for metric in app.metric}, {
            "Acquisti nel pilota": "8", "Famiglie di acquisto": "6", "Famiglie con più acquisti": "2",
            "Fornitori collegati": "7",
        })
        families = next(table.value for table in app.dataframe if "Giorni tra gli ultimi due" in table.value)
        paper = families.loc[families["Famiglia"] == "Carta per fotocopie"].iloc[0]
        self.assertEqual(paper["Acquisti"], 2)
        self.assertEqual(paper["Importo aggiudicato rilevato (€)"], Decimal("75637.35"))
        self.assertEqual(paper["Giorni tra gli ultimi due"], 331)
        self.assertEqual(paper["Ultimi due fornitori"], "Nomi diversi nelle fonti")
        taxi = families.loc[families["Famiglia"] == "Servizi taxi"].iloc[0]
        self.assertEqual(taxi["Ultimi due fornitori"], "Stesso fornitore (ANAC)")
        self.assertEqual(families.iloc[0]["Famiglia"], "Servizi per parchi e spazi pubblici")
        self.assertEqual(families.iloc[0]["Importo aggiudicato rilevato (€)"], Decimal("234350.13"))
        self.assertTrue(any("**61%**" in paragraph.value for paragraph in app.markdown))
        suppliers = next(table.value for table in app.dataframe if "Trimestri con acquisti" in table.value)
        self.assertEqual(sorted(suppliers["Acquisti collegati"]), [1] * 6 + [2])
        graph = json.loads(app.get("bidi_component")[0].proto.json)
        self.assertEqual([frame["coverage"]["lots"] for frame in graph["timeline"]], [1, 0, 0, 0, 1, 1, 0, 0, 5])
        self.assertEqual(
            {lot["cig"] for lot in graph["purchaseLots"]},
            {
                "B74CDCBF1E", "BBA65B24F2", "A06FE1BEB3", "BBE08C7F5A", "BB9CF18D2B",
                "B7FA251490", "BC225CDADC", "Z3D3AE7A81",
            },
        )
        self.assertEqual(
            {family["category"]: family["amount"] for family in graph["categories"]}["Carta per fotocopie"], 2,
        )
        self.assertEqual(len(next(table.value for table in app.dataframe if "CIG accordo quadro" in table.value)), 12)
        self.assertEqual(app.selectbox(key="pilot_detail").value, "BBE08C7F5A")
        self.assertEqual(len(next(table.value for table in app.dataframe if "Offerente" in table.value)), 13)
        self.assertEqual(len(next(table.value for table in app.dataframe if "Prezzo unitario (€)" in table.value)), 5)
        app.selectbox(key="pilot_detail").set_value("BB9CF18D2B").run()
        self.assertEqual(len(next(table.value for table in app.dataframe if "Prezzo unitario (€)" in table.value)), 4)

        app.sidebar.multiselect(key="pilot_year").set_value([2023]).run()
        self.assertEqual(app.metric[0].value, "1")
        filtered = next(table.value for table in app.dataframe if "Giorni tra gli ultimi due" in table.value)
        self.assertEqual(filtered["Famiglia"].tolist(), ["Prodotti per la pulizia"])
        self.assertEqual(filtered["Importo aggiudicato rilevato (€)"].tolist(), [Decimal("10501.00")])
        self.assertTrue(filtered["Giorni tra gli ultimi due"].isna().all())
        self.assertFalse(any("del valore di aggiudicazione rilevato" in paragraph.value for paragraph in app.markdown))
        app.selectbox(key="pilot_detail").set_value("Z3D3AE7A81").run()
        prices = next(table.value for table in app.dataframe if "Prezzo unitario (€)" in table.value)
        self.assertEqual(prices["Prezzo unitario (€)"].tolist(), ["3.20", "2.20", "3.20"])
        self.assertTrue(any("Comunicazione SmartCIG" in caption.value for caption in app.caption))
        next(button for button in app.button if button.label == "Apri accordo quadro").click().run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.selectbox(key="pilot_detail").value, "ZF439C1C7A")
        offers = next(table.value for table in app.dataframe if "Offerente" in table.value)
        self.assertEqual(offers["Importo offerto (€)"].tolist(), [
            "18167.13", "18853.19", "24619.77", "30742.27", "34411.14",
        ])

        app.sidebar.multiselect(key="pilot_year").set_value([]).run()
        app.sidebar.multiselect(key="pilot_family").set_value(["Carta per fotocopie"]).run()
        self.assertEqual(app.metric[0].value, "2")
        self.assertEqual(len(next(table.value for table in app.dataframe if "CIG accordo quadro" in table.value)), 4)
        app.session_state["active_view"] = "Appalti ANAC"
        app.run()
        self.assertEqual(app.metric[0].value, italian_number(len(read_procurement(ANAC_FILE))))
        self.assertFalse(json.loads(app.get("bidi_component")[0].proto.json).get("purchaseFrequency"))

    def test_anac_insights_show_coordination_and_procedure_values(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Analisi ANAC"
        app.run()
        app.multiselect(key="insight_years").set_value([2024, 2025]).run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertFalse(app.error, list(app.error))
        charts = app.get("vega_lite_chart")
        self.assertEqual(len(charts), 3)
        centers = convert_arrow_bytes_to_pandas_df(charts[1].proto.data.data)
        self.assertEqual(centers.loc[centers["selezionato"], ["trimestre", "centri"]].values.tolist(), [["T4 2025", 8]])
        procedures = convert_arrow_bytes_to_pandas_df(charts[2].proto.data.data)
        center = app.selectbox(key="insights_procedure_center")
        self.assertEqual(center.value, "DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA")
        self.assertEqual(procedures[["lotti", "procedure"]].values.tolist(), [[11, 1], [11, 11]])
        self.assertEqual(procedures["valore"].tolist(), [44069895.73, 1503042.26])
        lot_tables = [table.value for table in app.dataframe if "CIG" in table.value]
        self.assertEqual([len(table) for table in lot_tables], [38, 11, 11, 16])
        self.assertEqual(lot_tables[2]["Numero di gara"].nunique(), 11)
        self.assertEqual(lot_tables[3]["Numero di gara"].nunique(), 14)

        self.assertNotIn("AREA C.F.O. - CANONI", center.options)
        self.assertNotIn("AREA CULTURA E INNOVAZIONE", center.options)
        center.set_value("STAZIONE UNICA APPALTANTE - ACQUISTI").run()
        self.assertFalse(app.exception, list(app.exception))
        procedures = convert_arrow_bytes_to_pandas_df(app.get("vega_lite_chart")[2].proto.data.data)
        self.assertEqual(procedures[["lotti", "procedure"]].values.tolist(), [[9, 1], [9, 9]])
        app.session_state["insights_procedure_center"] = "AREA C.F.O. - CANONI"
        # Rerun with the saved server value before the browser sends widget state.
        app._run()
        self.assertEqual(app.selectbox(key="insights_procedure_center").value, "DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA")
        app.selectbox(key="insights_cpv").set_value("79952000-2").run()
        self.assertFalse(app.exception, list(app.exception))
        coordination_lots = next(table.value for table in app.dataframe if "Centro di costo" in table.value)
        self.assertEqual(coordination_lots["Centro di costo"].nunique(), 6)

    def test_anac_coordination_bar_selects_the_quarter_and_its_lots(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Analisi ANAC"
        app.run()
        app.multiselect(key="insight_years").set_value([2024, 2025]).run()
        quarter_input = "insights_coordination_period"
        def coordination_lots():
            return next(table.value for table in app.dataframe if "Centro di costo" in table.value)

        peak_lots = coordination_lots()
        self.assertEqual(app.selectbox(key=quarter_input).value, (2025, 4))

        # AppTest has no chart click method, so pass the selection sent by the browser.
        widgets = app._tree.get_widget_states()
        chart = next(chart for chart in app.get("vega_lite_chart") if "coordination_quarter" in chart.proto.selection_mode)
        selection = widgets.widgets.add(id=chart.proto.id)
        selection.string_value = json.dumps({
            "selection": {"coordination_quarter": [{"periodo": "2025-T3"}]},
        })
        app._run(widgets)

        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.selectbox(key=quarter_input).value, (2025, 3))
        self.assertEqual(coordination_lots()["Centro di costo"].nunique(), 6)
        self.assertTrue(set(coordination_lots()["CIG"]).isdisjoint(peak_lots["CIG"]))
        app.selectbox(key=quarter_input).set_value((2025, 4)).run()
        self.assertTrue(coordination_lots().equals(peak_lots))

    def test_lower_insights_follow_category_and_center_together(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        app.session_state["active_view"] = "Analisi ANAC"
        app.run()
        app.multiselect(key="insight_years").set_value([2024, 2025]).run()
        lots = [lot for lot in read_procurement(ANAC_FILE) if lot.publication_year in (2024, 2025)]
        category = "Sanità e assistenza sociale"
        center = "DIREZIONE POLITICHE SOCIALI COMUNE DI GENOVA"
        category_key, center_key = "insight_treemap_category_detail", "insight_treemap_center_detail"

        def displayed_cigs():
            return {cig for table in app.dataframe if "CIG" in table.value for cig in table.value["CIG"]}

        def coordination_codes(scoped_lots):
            return {lot.cpv_code for lot in scoped_lots if lot.procedure == "AFFIDAMENTO DIRETTO"
                    and lot.outcome == "AGGIUDICATA" and lot.cost_center.strip()
                    and lot.cpv_code not in {"", "99999999"}}

        app.selectbox(key="insights_cpv").set_value("79952000-2").run()
        app.selectbox(key=category_key).set_value(category).run()
        self.assertFalse(app.exception, list(app.exception))
        category_lots = [lot for lot in lots if lot.category == category]
        cpv = app.selectbox(key="insights_cpv")
        self.assertEqual({option.rsplit(" · ", 1)[1] for option in cpv.options}, coordination_codes(category_lots))
        self.assertIn(cpv.value, coordination_codes(category_lots))
        self.assertNotEqual(cpv.value, "79952000-2")
        self.assertTrue(cpv.proto.set_value)
        self.assertTrue(cpv.proto.raw_value.endswith(f" · {cpv.value}"))
        category_cigs = displayed_cigs()
        self.assertTrue(category_cigs)
        self.assertTrue(category_cigs <= {lot.cig for lot in category_lots})
        app.radio(key="insight_treemap_group").set_value("Centro di costo").run()
        widgets = app._tree.get_widget_states()
        selection = widgets.widgets.add(id=app.get("vega_lite_chart")[0].proto.id)
        selection.string_value = json.dumps({"selection": {"tile": [{"gruppo": center}]}})
        app._run(widgets)
        self.assertFalse(app.exception, list(app.exception))
        self.assertEqual(app.selectbox(key=category_key).value, category)
        self.assertEqual(app.selectbox(key=center_key).value, center)
        center_lots = [lot for lot in category_lots if lot.cost_center == center]
        cpv = app.selectbox(key="insights_cpv")
        self.assertEqual({option.rsplit(" · ", 1)[1] for option in cpv.options}, coordination_codes(center_lots))
        self.assertIn(cpv.value, coordination_codes(center_lots))
        center_cigs = displayed_cigs()
        self.assertTrue(center_cigs)
        self.assertTrue(center_cigs <= {lot.cig for lot in center_lots})
        self.assertEqual(app.selectbox(key="insights_procedure_center").value, center)

        app.button(key="insight_reset").click().run()
        self.assertFalse(app.exception, list(app.exception))
        self.assertIsNone(app.selectbox(key=category_key).value)
        self.assertIsNone(app.selectbox(key=center_key).value)
        self.assertTrue(displayed_cigs() - center_cigs)

    def test_network_filters_apply_and_survive_view_switches(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            self.assertEqual(
                {widget.key for widget in app.sidebar.multiselect},
                {"anac_year", "anac_type", "anac_category"},
            )
            self.assertEqual(app.sidebar.radio(key="anac_measure").value, "lot_amount")
            app.sidebar.multiselect(key="anac_year").set_value([2026])
            app.sidebar.multiselect(key="anac_type").set_value(["LAVORI"])
            app.sidebar.radio(key="anac_measure").set_value("award_amount").run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertFalse(app.error, list(app.error))
            component = next(
                item.proto for item in app.get("bidi_component") if item.proto.component_name == "anac_network"
            )
            network = json.loads(component.json)
            categories = network["categories"]
            nodes = network["suppliers"]
            self.assertTrue(nodes)
            datasets = ROOT / "datasets"
            lots = [
                lot for lot in read_procurement(datasets / "ANAC_Comune_di_Genova_2024-2026.csv")
                if lot.publication_year == 2026 and lot.contract_type == "LAVORI"
            ]
            links, names = read_awardees(datasets / "ANAC_Aggiudicatari_Comune_di_Genova_2024-2026.csv")
            lots_by_category = defaultdict(list)
            lots_by_quarter = defaultdict(list)
            for lot in lots:
                lots_by_category[lot.category].append(lot)
                quarter = (int(lot.published_on[5:7]) - 1) // 3 + 1
                lots_by_quarter[quarter].append(lot)
            self.assertEqual({row["category"] for row in categories}, set(lots_by_category))
            for row in categories:
                group = lots_by_category[row["category"]]
                amounts = [lot.award_amount for lot in group if lot.award_amount is not None]
                self.assertEqual(row["lots"], len(group))
                self.assertEqual(row["amount"], float(sum(amounts)))
                self.assertEqual(row["amount_label"] == "Non disponibile", not amounts)
            expected_wins = Counter(
                (lot.category, names[supplier])
                for lot in lots for supplier in links.get(lot.cig, ())
            )
            self.assertEqual(
                {
                    (categories[edge["category"]]["category"], nodes[edge["supplier"]]["name"]): edge["wins"]
                    for edge in network["edges"]
                },
                expected_wins,
            )
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(metrics["Lotti pubblicati"], str(len(lots)))
            quarters = network["timeline"]
            self.assertEqual([frame["label"] for frame in quarters], [f"T{i} 2026" for i in range(1, 5)])
            self.assertEqual(
                [frame["coverage"] for frame in quarters],
                [
                    {
                        "lots": len(group),
                        "linked": sum(bool(links.get(lot.cig)) for lot in group),
                        "reported": sum(lot.award_amount is not None for lot in group),
                    }
                    for group in (lots_by_quarter[quarter] for quarter in range(1, 5))
                ],
            )
            self.assertEqual(
                [sum(wins) for wins in zip(*(frame["edges"] for frame in quarters))],
                [edge["wins"] for edge in network["edges"]],
            )
            self.assertEqual(
                [sum(wins) for wins in zip(*(frame["suppliers"] for frame in quarters))],
                [node["wins"] for node in nodes],
            )
            for index, category in enumerate(categories):
                self.assertEqual(
                    sum(frame["categories"][index]["lots"] for frame in quarters if frame["categories"][index]),
                    category["lots"],
                )

            lot = next(lot for lot in lots if lot.cig in links)
            awardee = min(links[lot.cig])
            wins = expected_wins[lot.category, names[awardee]]
            app.multiselect(key="anac_category").set_value([lot.category])
            app.selectbox(key="anac_awardee").set_value(awardee)
            app.radio(key="anac_measure").set_value("lot_amount").run()
            self.assertFalse(app.exception, list(app.exception))
            self.assertFalse(app.error, list(app.error))
            supplier_frame = next(table.value for table in app.dataframe if "Lotti collegati" in table.value)
            self.assertEqual(supplier_frame.to_dict("records"), [{
                "Categoria CPV": lot.category, "Aggiudicatario": names[awardee], "Lotti collegati": wins,
            }])
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(metrics["Lotti pubblicati"], str(wins))
            app.session_state["active_view"] = "Analisi ANAC"
            app.run()
            self.assertFalse(app.exception, list(app.exception))

            app.session_state["active_view"] = "Appalti ANAC"
            app.run()
            self.assertEqual(app.sidebar.multiselect(key="anac_year").value, [2026])
            self.assertEqual(app.sidebar.selectbox(key="anac_awardee").value, awardee)
            self.assertEqual(app.sidebar.radio(key="anac_measure").value, "lot_amount")
            self.assertEqual(app.metric[0].value, str(wins))


if __name__ == "__main__":
    unittest.main()
