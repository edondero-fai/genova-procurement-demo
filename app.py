"""Streamlit entry point for the Genoa procurement dashboard."""

import csv
import logging
import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import partial
from itertools import accumulate
from pathlib import Path

import altair as alt
import streamlit as st
from openai import OpenAI, OpenAIError
from pydantic import ValidationError
from streamlit.delta_generator import DeltaGenerator

from dashboard_agents.anac.agent import MODEL, run_turn
from dashboard_agents.anac.insights import (
    DEFAULT_REQUEST, MATCH_DAYS, SELECTION_GUIDE, SIMILARITY_THRESHOLD, DisplayedPlot, InsightExchange, InsightReply,
    InsightResult, InsightView, PlotSelection, explain_plot_selection, insight_dimension_label, resolve_plot_selection,
    request_selection_commentary, run_insights, selection_commentary_payload, selection_lot_metadata,
)
from dashboard_agents.anac.tools import (
    ANALYSIS_SLOT, NETWORK, ChartSpec as AnacChartSpec, Layout as AnacLayout, UpdateNetworkDetail, chart_shape,
    overlay_amount_result,
)
from dashboard_agents.anac.usage import USD_SCALE, TurnUsage, save_usage, usage_history
from anac_embeddings import ARTIFACT_NAME, read_embeddings, source_hash
from anac_queries import (
    DIMENSION_LABELS as ANAC_DIMENSIONS,
    METRIC_LABELS as ANAC_METRICS,
    MONEY as ANAC_MONEY,
    PROCEDURE_LOT_STRUCTURES,
    TIME as ANAC_TIME,
    Aggregate,
    AnacData,
    QueryError,
    Scope as AnacScope,
    SupplierTeam,
    TopCostCenterTrend,
    aggregate_anac,
    query_scope,
    rank_supplier_teams,
    supplier_team_lots,
    trend_rows,
)
from pilot import PILOT_FILES, PilotLot, purchase_network, read_pilot
from procurement import ProcurementLot, read_awardees, read_procurement, supply_lot_comparisons, winning_pairs
from procurement_network import (
    CPV_CATEGORY_COLORS,
    NetworkDetails,
    NetworkSelection,
    NetworkView,
    awardee_counts,
    category_amounts,
    coverage,
    detail_totals,
    network_data,
    network_lots,
    publication_quarter,
    quarter_range,
    selected_network_lots,
)

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
ANAC_FILE = ROOT / "datasets" / "ANAC_Comune_di_Genova_2024-2026.csv"
AWARDEES_FILE = ROOT / "datasets" / "ANAC_Aggiudicatari_Comune_di_Genova_2024-2026.csv"
HISTORICAL_CIG_FILE = ROOT / "datasets" / "ANAC_CIG_Comune_di_Genova_2023.csv"
SMARTCIG_FILE = ROOT / "datasets" / "ANAC_SmartCIG_Comune_di_Genova_2023.csv"
ANAC_MEASURES = {
    "lot_amount": "Valore dei lotti",
    "award_amount": "Importi di aggiudicazione disponibili",
}
VIEW_INPUTS = {
    "Appalti ANAC": (
        "anac_year", "anac_period", "anac_type", "anac_center", "anac_category", "anac_cpv",
        "anac_awarded", "anac_awardee", "anac_measure", "anac_treemap_group",
    ),
    "Analisi ANAC": (
        "insights_cpv", "insights_coordination_period", "insights_procedure_center", "insights_procedure",
        "insights_pair", "insight_years", "insight_treemap_group", "insight_treemap_category_detail",
        "insight_treemap_center_detail",
    ),
    "Frequenza acquisti": (
        "frequency_view", "frequency_year", "frequency_center", "frequency_category", "frequency_cpv", "frequency_awarded",
        "frequency_quarter", "smartcig_search", "pilot_year", "pilot_family", "pilot_supplier", "pilot_detail",
        "supply_match_type", "supply_match_date", "supply_match_period", "supply_match_cpv",
        "supply_match_center", "supply_match_level",
    ),
}


def italian_number(value: Decimal | float | int, places: int = 0) -> str:
    return format(value, f",.{places}f").translate(str.maketrans(",.", ".,"))


def euro(value: Decimal | float | int) -> str:
    return f"€ {italian_number(value, 2)}"


def display_period(period: str) -> str:
    year, quarter = period.split("-T")
    return f"T{quarter} {year}"


def period_key(period: tuple[int, int]) -> str:
    year, quarter = period
    return f"{year}-T{quarter}"


def cost_center_label(center: str) -> str:
    return center or "Centro non indicato"


def file_version(path: Path) -> tuple[Path, int, int]:
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


@st.cache_data(max_entries=2)
def cached_procurement(version: tuple[Path, int, int]) -> list[ProcurementLot]:
    path, _, _ = version
    return read_procurement(path)


@st.cache_data(max_entries=2)
def cached_embeddings(version: tuple[Path, int, int], source: tuple[Path, int, int]):
    return read_embeddings(version[0], source_hash(source[0]))


@st.cache_data(max_entries=2)
def cached_awardees(version: tuple[Path, int, int]) -> tuple[dict[str, set[str]], dict[str, str]]:
    path, _, _ = version
    return read_awardees(path)


@st.cache_data(max_entries=2)
def cached_winning_pairs(
    version: tuple[Path, int, int], awarded_cigs: set[str],
) -> dict[tuple[str, str], list[str]]:
    path, _, _ = version
    return winning_pairs(path, awarded_cigs)


@st.cache_data(max_entries=4)
def cached_supplier_comparisons(
    lot_version: tuple[Path, int, int], awardee_version: tuple[Path, int, int],
    contract_type: str, by_award: bool,
):
    links, _ = cached_awardees(awardee_version)
    return supply_lot_comparisons(cached_procurement(lot_version), links, contract_type=contract_type, by_award=by_award)


@st.cache_data(max_entries=2)
def cached_pilot(
    versions: tuple[tuple[Path, int, int], ...], awardee_version: tuple[Path, int, int],
):
    enrichment, offers, prices = (path for path, _, _ in versions)
    links, names = cached_awardees(awardee_version)
    return read_pilot((enrichment, offers, prices), links, names)


@st.cache_resource
def procurement_component():
    return st.components.v2.component(
        "anac_network",
        html="""
        <div class="network-shell">
        <ul class="network-key" aria-label="Come leggere la rete" hidden>
            <li><span class="network-swatch-category"></span>Categorie · importo</li>
            <li><span class="network-swatch-supplier"></span>Aggiudicatari · lotti vinti</li>
            <li class="network-key-center" hidden><span class="network-swatch-center"></span>Centri di costo · lotti</li>
        </ul>
        <div class="network-controls network-view-controls">
            <label>Rotazione (°) <input type="range" min="0" max="360" value="0" step="1"></label>
            <output>0°</output>
            <button type="button">Ripristina vista</button>
        </div>
        <div class="network-stage">
            <svg class="network-viewport" tabindex="0" role="group"
                aria-label="Rete ANAC. Clicca su una bolla per selezionarla. Trascina o usa le frecce per ruotare."></svg>
            <aside class="network-ranking" aria-label="Categorie di spesa" hidden>
                <h3>Categorie principali</h3>
                <p></p>
                <ol id="network-ranked-categories"></ol>
                <button type="button" class="network-ranking-toggle"
                    aria-expanded="false" aria-controls="network-ranked-categories" hidden>Mostra altri</button>
            </aside>
        </div>
        <div class="network-controls network-timeline">
            <button type="button" class="network-play">Riproduci</button>
            <label>Trimestre <input class="network-quarter" type="range" min="0" value="0" step="1"></label>
            <output class="network-period">Tutti i periodi</output>
        </div>
        <p class="network-coverage" role="status"></p>
        <p class="network-selection" role="status" hidden></p>
        <figure class="network-trend" hidden>
            <figcaption></figcaption>
            <svg viewBox="0 0 480 156" role="img"></svg>
        </figure>
        <div class="network-purchase-details" hidden></div>
        <ul class="network-legend" aria-label="Famiglie di acquisto" hidden></ul>
        </div>
        """,
        css=(ROOT / "procurement_network.css").read_text(encoding="utf-8"),
        js=(ROOT / "procurement_network.js").read_text(encoding="utf-8"),
    )


def show_procurement_chart(
    lots: Sequence[ProcurementLot], counts: Counter[tuple[str, str]], names: dict[str, str], measure: str,
    links: dict[str, set[str]], awardee: str | None, periods: Sequence[tuple[int, int]], last_publication: str,
    view: NetworkView, selection: NetworkSelection | None, detail: UpdateNetworkDetail | None,
    analysis_focus: Sequence[NetworkSelection] = (), *, usage_path: Path | None = None,
) -> None:
    st.subheader("La rete degli appalti")
    focus = view.focus
    if focus:
        label = names.get(focus.key, "Aggiudicatario") if focus.kind == "awardee" else focus.key
        st.caption(f"{'Filtro della rete' if focus.mode == 'filter' else 'In evidenza'} · {label}")
        if focus.mode == "filter":
            lots, awardee = network_lots(lots, links, awardee, view)
            if not lots:
                st.info("Nessun lotto nella rete per il focus e i filtri attuali.")
                return
            counts = awardee_counts(lots, links, awardee)
    st.caption("Esplora i legami tra categorie e aggiudicatari. Riproduci i trimestri per vedere come cambiano.")
    if view.awardee_links == "none":
        st.caption("Collegamenti agli aggiudicatari nascosti.")
    elif view.awardee_links == "category_only" and view.show_cost_centers:
        st.caption("Collegamenti diretti tra centri di costo e aggiudicatari nascosti.")
    groups: dict[tuple[int, int], list[ProcurementLot]] = defaultdict(list)
    for lot in lots:
        groups[publication_quarter(lot)].append(lot)
    snapshots = [
        (
            display_period(f"{year}-T{quarter}"), category_amounts(groups[year, quarter], measure, euro),
            awardee_counts(groups[year, quarter], links, awardee), coverage(groups[year, quarter], links),
        )
        for year, quarter in periods
    ]
    categories = category_amounts(lots, measure, euro)
    graph = network_data(
        categories, counts, names, ANAC_MEASURES[measure], snapshots,
        details=NetworkDetails(view, lots, links, awardee, periods, analysis_focus)
        if view != NetworkView() or analysis_focus else None,
    )
    if focus and focus.mode == "highlight" and "focus" not in graph:
        st.info("Il nodo in evidenza non è presente con i filtri attuali.")
    if analysis_focus and not graph.get("analysisFocus"):
        st.info("La selezione dell’analisi non è presente nella rete con i filtri attuali.")
    graph["landing"] = True
    graph["coverage"] = coverage(lots, links)
    graph["selection"] = None
    selected_lots = selected_network_lots(lots, links, awardee, view, selection) if selection else []
    if selection and selected_lots:
        graph["selection"] = {"kind": selection.kind, "key": selection.key}
        if detail:
            totals = detail_totals(selected_lots)
            indices = [index for index, period in enumerate(periods) if detail.includes(period)]
            graph["detail"] = {
                "indices": indices,
                "series": [{
                    **series.model_dump(),
                    "values": [
                        None if selection.kind == "awardee" and (
                            periods[index][0] == 2023 or (snapshots[index][3]["lots"] and not snapshots[index][3]["linked"])
                        ) else float(totals.get(periods[index], {}).get(series.metric, 0))
                        for index in indices
                    ],
                } for series in detail.series],
            }
    procurement_component()(data=graph, key="anac_network", on_selection_change=lambda: None)
    st.caption(
        f"Fonte ANAC · Ultima pubblicazione nell’export: {last_publication}. "
        "Il trimestre aggiorna la rete. I totali qui sotto seguono i filtri laterali."
    )
    if measure == "award_amount" or any(node["amount"] == 0 for node in categories):
        st.caption("Il contorno indica un importo nullo o assente. Passa sul punto per leggere il valore.")
    if selection and selected_lots:
        dimension = ANAC_DIMENSIONS[selection.kind]
        label = names.get(selection.key, "Aggiudicatario") if selection.kind == "awardee" else selection.key
        note = "La selezione copre i trimestri dei filtri laterali. Il cursore cambia il trimestre della rete."
        if selection.kind == "awardee":
            note += " Gli importi sono riferiti ai lotti interi, anche quando gli aggiudicatari sono più di uno."
        show_appalti_selection(
            "anac_network", f"{dimension} · {label}", selected_lots, lots,
            {"grafico": "Rete degli appalti", "misura_valore_categorie": ANAC_MEASURES[measure], "note": note,
             "ultima_pubblicazione_nell_export": last_publication,
             "selezione_per_trimestre_di_pubblicazione": {
                 period_key(period): {"lotti": row["lot_count"], "valore_dei_lotti_eur": str(row["lot_amount"])}
                 for period, row in sorted(detail_totals(selected_lots).items())
             }}, usage_path,
        )


def treemap_tiles(
    groups: list[tuple[str, Decimal]], left: float = 0, top: float = 0,
    right: float = 1, bottom: float = 1,
) -> list[dict]:
    """Partition sorted positive totals into tiles sized by their share."""
    if len(groups) == 1:
        group, amount = groups[0]
        return [{"gruppo": group, "importo": euro(amount), "x0": left, "y0": top, "x1": right, "y1": bottom}]

    cumulative = list(accumulate(amount for _, amount in groups))
    total = cumulative[-1]
    split = min(range(1, len(groups)), key=lambda index: abs(2 * cumulative[index - 1] - total))
    fraction = float(cumulative[split - 1] / total)
    if (right - left) * 900 >= (bottom - top) * 400:
        middle = left + (right - left) * fraction
        return (
            treemap_tiles(groups[:split], left, top, middle, bottom)
            + treemap_tiles(groups[split:], middle, top, right, bottom)
        )
    middle = top + (bottom - top) * fraction
    return (
        treemap_tiles(groups[:split], left, top, right, middle)
        + treemap_tiles(groups[split:], left, middle, right, bottom)
    )


def show_expense_treemap(
    lots: Sequence[ProcurementLot], measure: str, *, prefix: str = "anac", show_breakdown: bool = True,
    usage_path: Path | None = None,
) -> tuple[tuple[str, str], ...]:
    st.subheader("Mappa delle spese")
    group_by = st.radio(
        "Raggruppa per", ("Categoria CPV", "Centro di costo"), horizontal=True, key=f"{prefix}_treemap_group",
    )
    by_category = group_by == "Categoria CPV"
    detail_dimension = "Centro di costo" if by_category else "Categoria CPV"
    amount_label = ANAC_MEASURES[measure]
    breakdown: dict[str, dict[str, Decimal]] = defaultdict(lambda: defaultdict(Decimal))
    for lot in lots:
        amount = getattr(lot, measure)
        if amount is not None:
            center = cost_center_label(lot.cost_center)
            group, detail = (lot.category, center) if by_category else (center, lot.category)
            breakdown[group][detail] += amount

    totals = {group: sum(parts.values()) for group, parts in breakdown.items()}
    groups = sorted(
        ((group, total) for group, total in totals.items() if total > 0),
        key=lambda entry: (-entry[1], entry[0]),
    )
    if not groups:
        st.info(f"{amount_label} · Nessun importo positivo per i filtri selezionati.")
        return ()

    action = (f"vedere la composizione per {detail_dimension.lower()}" if show_breakdown else "selezionare i lotti da analizzare")
    st.caption(f"{amount_label} · Clicca un rettangolo per {action}.")
    view_key = f"{prefix}_treemap_{'category' if by_category else 'center'}"
    detail_key = f"{view_key}_detail"
    revision_key = f"{view_key}_revision"
    revision = st.session_state.get(revision_key, 0)
    chart_key = f"{view_key}_{revision}" if revision else view_key

    def reset_tile_selection(key: str) -> None:
        # A picker change lets the previously clicked tile fire a new selection.
        st.session_state[key] = st.session_state.get(key, 0) + 1

    def select_tile() -> None:
        selected = st.session_state[chart_key].selection.get("tile", [])
        if selected and (group := selected[0].get("gruppo")) in totals:
            st.session_state[detail_key] = group

    selection = alt.selection_point(name="tile", fields=["gruppo"], toggle=False, clear=False)
    if by_category:
        color_scale = alt.Scale(domain=list(CPV_CATEGORY_COLORS), range=list(CPV_CATEGORY_COLORS.values()))
        dark_categories = [
            category for category, color in CPV_CATEGORY_COLORS.items() if color in {"#4c78a8", "#8e5c9e", "#bd525e"}
        ]
        label_color = alt.condition(
            alt.FieldOneOfPredicate(field="gruppo", oneOf=dark_categories), alt.value("#ffffff"), alt.value("#000000"),
        )
    else:
        color_scale = alt.Scale(range=["#14645f", "#235575", "#36567c", "#14697e", "#326460", "#414c75"])
        label_color = alt.value("#ffffff")
    chart = alt.Chart(alt.Data(values=treemap_tiles(groups)), description=f"{amount_label} per {group_by.lower()}")
    chart = chart.encode(
        x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 1], nice=False), axis=None),
        y=alt.Y("y0:Q", scale=alt.Scale(domain=[1, 0], nice=False), axis=None),
        tooltip=[alt.Tooltip("gruppo:N", title=group_by), alt.Tooltip("importo:N", title=amount_label)],
    )
    tiles = chart.mark_rect(cursor="pointer", stroke="#edf3f7", strokeWidth=1.5).encode(
        x2="x1:Q",
        y2="y1:Q",
        color=alt.Color("gruppo:N", legend=None, scale=color_scale),
    ).add_params(selection)
    if not show_breakdown and (active_tile := st.session_state.get(detail_key)) in totals:
        tiles = tiles.encode(
            opacity=alt.condition(alt.datum.gruppo == active_tile, alt.value(1), alt.value(0.55)),
        )
    labels = chart.transform_filter("height * (datum.y1 - datum.y0) >= 26 && width * (datum.x1 - datum.x0) >= 44").mark_text(
        align="left", baseline="top", dx=8, dy=7,
        limit=alt.ExprRef(expr="width * (datum.x1 - datum.x0) - 16"),
    ).encode(text="gruppo:N", color=label_color)
    st.altair_chart(
        (tiles + labels).properties(height=400).configure_view(stroke=None),
        width="stretch", on_select=select_tile, selection_mode="tile", key=chart_key,
    )
    if not show_breakdown:
        other_totals = defaultdict(Decimal)
        for parts in breakdown.values():
            for detail, amount in parts.items():
                other_totals[detail] += amount
        group_options = [group for group, _ in groups]
        detail_options = sorted((detail for detail, total in other_totals.items() if total > 0),
                                key=lambda detail: (-other_totals[detail], detail))
        category_options, center_options = (
            (group_options, detail_options) if by_category else (detail_options, group_options)
        )
        filters = []
        category, center = st.columns(2)
        for column, dimension, key, label, options in (
            (category, "category", "category", "Categoria CPV", category_options),
            (center, "cost_center", "center", "Centro di costo", center_options),
        ):
            picker_key = f"{prefix}_treemap_{key}"
            widget_key = f"{picker_key}_detail"
            if st.session_state.get(widget_key) not in options:
                st.session_state.pop(widget_key, None)
            value = column.selectbox(
                label, options, index=None, placeholder="Tutti", key=widget_key,
                on_change=reset_tile_selection, args=(f"{picker_key}_revision",),
            )
            if value is not None:
                filters.append((dimension, value))
        return tuple(filters)

    group = st.selectbox(
        "Gruppo da esplorare", [group for group, _ in groups], index=None,
        placeholder="Seleziona un gruppo", key=detail_key, on_change=reset_tile_selection, args=(revision_key,),
    )
    if group is not None:
        total = totals[group]
        st.markdown("#### Composizione delle spese")
        st.caption(f"{group} · {euro(total)}")
        st.dataframe(
            [
                {detail_dimension: detail, "Importo (€)": float(amount), "Quota": float(amount / total)}
                for detail, amount in sorted(breakdown[group].items(), key=lambda entry: (-entry[1], entry[0]))
            ],
            column_config={
                "Importo (€)": st.column_config.NumberColumn(format="%.2f"),
                "Quota": st.column_config.NumberColumn(format="percent"),
            },
            hide_index=True,
        )
        selected_lots = [lot for lot in lots if (lot.category if by_category else cost_center_label(lot.cost_center)) == group]
        show_appalti_selection(
            view_key, f"{group_by} · {group}", selected_lots, lots,
            {"grafico": "Mappa delle spese", "misura_visualizzata": amount_label,
             "importo_visualizzato_eur": str(total), "totale_dei_riquadri_visibili_eur": str(sum(value for _, value in groups))},
            usage_path,
        )
        return (("category" if by_category else "cost_center", group),)
    return ()


def show_awardee_categories(
    lots: Sequence[ProcurementLot], counts: Counter[tuple[str, str]],
    links: dict[str, set[str]], names: dict[str, str],
) -> None:
    st.subheader("Aggiudicatari per categoria")
    if not counts:
        st.info("Nessun aggiudicatario collegato ai lotti selezionati.")
        return
    linked_lots = sum(lot.cig in links for lot in lots)
    st.caption(
        f"Aggiudicatari collegati a {italian_number(linked_lots)} lotti su {italian_number(len(lots))}. "
        "Un lotto può avere più aggiudicatari. Gli importi sono aggregati per lotto."
    )
    st.dataframe(
        [
            {"Categoria CPV": category, "Aggiudicatario": names[provider_id], "Lotti collegati": count}
            for (category, provider_id), count in sorted(
                counts.items(), key=lambda item: (item[0][0], -item[1], names[item[0][1]].casefold()),
            )
        ],
        hide_index=True,
        width="stretch",
    )


def show_anac_usage(path: Path, *, view: str | None = None) -> None:
    with st.expander("Consumi e costi dell’assistente"):
        try:
            summary, recent = usage_history(path, view=view)
        except sqlite3.Error:
            logger.exception("Could not read ANAC assistant usage")
            st.warning("Lo storico dei consumi non è disponibile.")
            return
        if not summary or not summary["requests"]:
            st.caption("Nessuna richiesta registrata.")
            return
        total = f"${italian_number(Decimal(summary['cost']) / USD_SCALE, 6)}" if summary["reported_calls"] else "—"
        st.markdown(
            f"**Spesa totale stimata (USD) {total}** · "
            f"{italian_number(summary['requests'])} richieste · {italian_number(summary['tokens'])} token"
        )
        missing_calls = summary["calls"] - summary["reported_calls"]
        if missing_calls:
            st.warning(f"Consumi non comunicati dall’API per {italian_number(missing_calls)} chiamate.")
        st.caption(f"Ultime 25 richieste · {view or 'Questo server'} · Stime in USD alla tariffa standard OpenAI.")
        st.dataframe(
            [{
                "Data e ora (UTC)": row["started"][:19].replace("T", " "),
                **({"Pagina": row["view"] or "—"} if view is None else {}),
                "Modello": row["model"],
                "Esito": "Completata" if row["completed"] else "Interrotta",
                "Chiamate con consumi": f"{row['reported_calls']}/{row['calls']}",
                "Token input": row["input_tokens"] if row["reported_calls"] else None,
                "Token da cache": row["cached_tokens"] if row["reported_calls"] else None,
                "Token scritti in cache": row["cache_write_tokens"] if row["reported_calls"] else None,
                "Token output": row["output_tokens"] if row["reported_calls"] else None,
                "Costo stimato (USD)": row["cost"] / USD_SCALE if row["reported_calls"] else None,
            } for row in recent],
            column_config={"Costo stimato (USD)": st.column_config.NumberColumn(format="%.6f")},
            hide_index=True,
            width="stretch",
        )


def anac_assistant_window() -> DeltaGenerator:
    launcher = st.container(key="anac_assistant_launcher", width="content")
    return launcher.popover("Assistente ANAC", icon=":material/chat:", type="primary")


def show_anac_assistant(
    data: AnacData, scope: AnacScope, layout: AnacLayout, selection: NetworkSelection | None,
    periods: Sequence[tuple[int, int]], progress: DeltaGenerator, usage_path: Path,
) -> AnacLayout:
    enabled = bool(os.getenv("OPENAI_API_KEY"))
    with st.form("anac_assistant", clear_on_submit=True, border=False):
        prompt = st.text_input(
            "Chiedi all’assistente ANAC",
            placeholder="Mostra i primi cinque centri di costo per valore dei lotti nel 2025",
            max_chars=1200, disabled=not enabled, key="anac_prompt",
        )
        submitted = st.form_submit_button("Aggiorna vista", type="primary", disabled=not enabled)
    if not enabled:
        st.caption("Per attivare l’assistente ANAC, configura OPENAI_API_KEY sul server.")
    if submitted:
        if not prompt.strip():
            st.warning("Descrivi la vista o la modifica che vuoi ottenere.")
        else:
            st.chat_message("user").text(prompt.strip())
            feedback = st.chat_message("assistant").empty()
            status = feedback.status("Analisi della richiesta…")

            def show_plot_progress(label: str) -> None:
                progress.html(f"""
                    <div class="anac-chart-loading" role="status">
                        <div class="anac-chart-loading-icon" aria-hidden="true"></div>
                        <div><strong>Preparazione della vista ANAC</strong><span>{label}</span></div>
                    </div>
                """)

            show_plot_progress("Analisi della richiesta…")

            def show_tool_progress(tool_name: str) -> None:
                label = (
                    "Elaborazione dei dati ANAC…" if tool_name.startswith("query_")
                    else "Preparazione delle modifiche alla vista…"
                )
                status.update(label=label)
                show_plot_progress(label)

            started = datetime.now(UTC)
            usage = TurnUsage()
            completed = False
            try:
                with OpenAI(max_retries=0) as client:
                    updated_layout, message = run_turn(
                        client, prompt.strip(), data, scope, layout, usage, selection, periods,
                        on_tool_call=show_tool_progress,
                    )
                completed = True
                st.session_state.anac_layout = updated_layout
                if updated_layout != layout:
                    status.update(label=message, state="complete")
                else:
                    feedback.text(message)
                layout = updated_layout
            except QueryError as error:
                feedback.warning(str(error))
            except ValidationError:
                feedback.warning("L’assistente ANAC ha restituito una risposta non valida. Riformula la richiesta.")
            except (OpenAIError, OSError):
                feedback.error("Assistente ANAC non disponibile. Controlla la configurazione e riprova.")
            finally:
                try:
                    save_usage(usage_path, started, MODEL, completed, usage, view="Appalti ANAC")
                except sqlite3.Error:
                    logger.exception("Could not save ANAC assistant usage")
                    st.warning("Non è stato possibile registrare i consumi di questa richiesta.")
    if (layout.charts or layout.analysis or layout.network_measure
            or layout.network_view != NetworkView() or layout.network_detail) and st.button(
        "Ripristina dashboard ANAC", key="anac_reset",
    ):
        st.session_state.pop("anac_layout", None)
        return AnacLayout()
    return layout


def anac_dimension_label(dimension: str, value: str) -> str:
    if dimension == "quarter":
        return display_period(value)
    if dimension == "procedure_lot_structure":
        return PROCEDURE_LOT_STRUCTURES[value]
    return value or "Non indicato"


def anac_overlay_chart(
    records: list[dict], dimensions: list[str], *, time_axis: bool, count_label: str, amount_label: str,
) -> alt.LayerChart:
    group_label = dimensions[0]
    if len(dimensions) == 2:
        group_label = "Gruppo"
        records = [
            {**record, group_label: " · ".join(record[dimension] for dimension in dimensions)}
            for record in records
        ]
    labels = [record[group_label] for record in records]
    base = alt.Chart(alt.Data(values=records)).encode(
        x=alt.X(
            field=group_label, type="ordinal", sort=labels, title=None,
            axis=alt.Axis(labelAngle=0 if len(labels) <= 6 else -35, labelOverlap="greedy", labelLimit=100),
        ),
        tooltip=[
            *(alt.Tooltip(field=dimension, type="nominal") for dimension in dimensions),
            alt.Tooltip(field=count_label, type="quantitative", format=",d"),
            alt.Tooltip(field=amount_label, type="quantitative", format=",.2f"),
        ],
    )
    counts = base.mark_bar(color="#2563eb", opacity=0.78, size=32).encode(y=alt.Y(
        field=count_label, type="quantitative", title=f"{count_label} · barre",
        scale=alt.Scale(zero=True), axis=alt.Axis(tickMinStep=1, format="d"),
    ))
    amounts = (
        base.mark_line(point=True, color="#b45309", invalid="break-paths-show-domains")
        if time_axis else base.mark_point(color="#b45309", size=125, filled=True, shape="diamond")
    ).encode(y=alt.Y(
        field=amount_label, type="quantitative", title=f"{amount_label} · {'linea' if time_axis else 'rombi'}",
        scale=alt.Scale(zero=True), axis=alt.Axis(orient="right", grid=False, format=".3~s"),
    ))
    return (counts + amounts).resolve_scale(y="independent").properties(height=340)


def show_anac_aggregate(
    chart_id: str, spec: AnacChartSpec, data: AnacData, scope: AnacScope,
) -> Aggregate | None:
    query = spec.query
    metric = ANAC_METRICS[query.metric]
    money = query.metric in ANAC_MONEY
    unit_label = f"{metric} (€)" if money else metric
    amount_label = f"{ANAC_METRICS[spec.overlay_amount]} (€)" if spec.overlay_amount else None
    display_measure = f"{metric} e {ANAC_METRICS[spec.overlay_amount].lower()}" if spec.overlay_amount else metric
    dimensions = [ANAC_DIMENSIONS[key] for key in query.group_by]
    title = f"{display_measure} per {' e '.join(label.lower() for label in dimensions)}" if dimensions else display_measure
    if query.metric == "cost_center_count" and query.group_by == ["quarter"]:
        title = "Centri di costo per trimestre"
    st.subheader(title)
    amount_result = None
    try:
        result = aggregate_anac(data, scope, query)
        result.require_values(query)
        cardinalities = result.cardinalities(query)
        if spec.overlay_amount:
            amount_result = overlay_amount_result(data, scope, query, result, spec.overlay_amount)
        else:
            chart_shape(query, spec.kind, cardinalities)
    except QueryError as error:
        st.info(str(error))
        return
    if result.cost_center:
        label = "Centro di costo con il totale più alto" if isinstance(query, TopCostCenterTrend) else "Centro di costo"
        st.caption(f"{label} · {result.cost_center}")
    if result.overrides:
        filters = [f"{label} · {', '.join(values) if values else 'tutti'}" for label, values in result.overrides]
        st.caption("Filtri della richiesta · " + " · ".join(filters))
    if "procedure_lot_structure" in query.group_by:
        coverage_note = "La struttura si basa sui CIG distinti per numero di gara negli export ANAC disponibili."
        if result.lots_without_procedure:
            coverage_note += f" Lotti esclusi perché senza numero di gara: {italian_number(result.lots_without_procedure)}."
        st.caption(coverage_note)
        if query.metric == "procedure_count" and ANAC_TIME.intersection(query.group_by):
            st.caption("Una gara con lotti pubblicati in più periodi è conteggiata in ciascuno di quei periodi.")
    if spec.kind == "metric":
        value = result.rows[0][1]
        st.metric(unit_label, euro(value) if money else italian_number(value))
    else:
        time_overlay = spec.kind == "overlay" and len(dimensions) == 1 and query.group_by[0] in ANAC_TIME
        rows = trend_rows(result, query) if spec.kind == "line" or time_overlay else result.rows
        records = [
            {**{label: anac_dimension_label(dimension, key)
                for label, dimension, key in zip(dimensions, query.group_by, keys)}, unit_label: value}
            for keys, value in rows
        ]
        column_config = {unit_label: st.column_config.NumberColumn(format="%.2f" if money else "%d")}
        if amount_label and amount_result:
            amounts = dict(amount_result.rows)
            for (keys, _), record in zip(rows, records):
                amount = amounts.get(keys)
                record[amount_label] = float(amount) if spec.kind == "overlay" and amount is not None else amount
            column_config[amount_label] = st.column_config.NumberColumn(format="%.2f")
        chart = None
        if spec.kind == "table":
            st.dataframe(
                records, hide_index=True, width="stretch", key=f"anac_table_{chart_id}",
                column_config=column_config,
            )
        elif spec.kind == "overlay" and amount_label:
            chart = anac_overlay_chart(
                records, dimensions, time_axis=time_overlay, count_label=unit_label, amount_label=amount_label,
            )
        else:
            labels_in_order = [
                [anac_dimension_label(dimension, key) for key in sorted({keys[index] for keys, _ in rows})]
                for index, dimension in enumerate(query.group_by)
            ]
            for record in records:
                if record[unit_label] is not None:
                    record[unit_label] = float(record[unit_label])
            fields = [
                {"field": label, "type": "ordinal" if dimension in ANAC_TIME else "nominal",
                 "sort": labels_in_order[index]}
                for index, (label, dimension) in enumerate(zip(dimensions, query.group_by))
            ]
            values = {"field": unit_label, "type": "quantitative"}
            tips = [alt.Tooltip(field=label, type="nominal") for label in dimensions]
            tips.append(alt.Tooltip(**values, format=",.2f" if money else ",d"))
            base = alt.Chart(alt.Data(values=records), description=title).encode(tooltip=tips)
            time_bars = spec.kind == "bar" and len(fields) == 1 and query.group_by[0] in ANAC_TIME
            if spec.kind == "line" or time_bars:
                time = next(index for index, dimension in enumerate(query.group_by) if dimension in ANAC_TIME)
                label_values = len(fields) == 1 and not money and len(rows) <= 8
                y_axis = alt.Axis(format="d", tickMinStep=1) if not money else alt.Axis()
                y = alt.Y(**values, title=None if len(fields) == 1 and not money else unit_label, axis=y_axis)
                if label_values:
                    maximum = max(value for _, value in rows if value is not None)
                    y = y.scale(domainMax=max(1, float(maximum) * 1.15))
                time_base = base.encode(
                    x=alt.X(**fields[time], title=None, axis=alt.Axis(
                        labelAngle=0 if len(labels_in_order[time]) <= 8 else -35, labelOverlap="greedy",
                    )),
                    y=y,
                )
                chart = (
                    time_base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    if time_bars else time_base.mark_line(point=True, invalid="break-paths-show-domains")
                )
                if len(fields) == 2:
                    chart = chart.encode(color=alt.Color(**fields[1 - time]))
                if label_values:
                    chart += time_base.mark_text(dy=-10, fontSize=13).encode(text=alt.Text(**values, format=",d"))
                chart = chart.properties(height=270)
            elif spec.kind == "heatmap":
                chart = base.mark_rect().encode(
                    x=alt.X(**fields[0], axis=alt.Axis(labelLimit=100)),
                    y=alt.Y(**fields[1], axis=alt.Axis(labelLimit=150)),
                    color=alt.Color(**values),
                )
            else:
                bars = fields[0].copy()
                if query.group_by[0] not in ANAC_TIME:
                    bars["sort"] = "-x"
                chart = base.mark_bar().encode(
                    x=alt.X(**values),
                    y=alt.Y(**bars, title=None, axis=alt.Axis(labelLimit=150, labelOverlap=False)),
                )
                if len(fields) == 2:
                    chart = chart.encode(yOffset=alt.YOffset(**fields[1]), color=alt.Color(**fields[1]))
                chart = chart.properties(height=max(240 if money else 220, 32 * cardinalities[0] + 52))
        if chart is not None:
            with st.container(key=f"anac_plot_{chart_id}"):
                st.altair_chart(chart, width="stretch", key=f"anac_chart_{chart_id}")
    if result.truncated:
        st.caption(f"Classifica limitata a {len(result.rows)} risultati.")
    award_result = amount_result if spec.overlay_amount == "award_amount" else result if query.metric == "award_amount" else None
    if award_result and award_result.missing:
        st.caption(f"Importo di aggiudicazione assente per {italian_number(award_result.missing)} lotti su "
                   f"{italian_number(award_result.lot_count)}.")
    if query.metric == "procedure_count" and result.missing:
        st.caption(f"Numero di gara assente per {italian_number(result.missing)} lotti su "
                   f"{italian_number(result.lot_count)}.")
    if query.metric == "awardee_count" or "awardee" in query.group_by:
        st.caption(f"Aggiudicatari collegati a {italian_number(result.linked)} lotti su {italian_number(result.lot_count)}. "
                   "Un lotto può avere più aggiudicatari.")
    if result.historical and (award_result or query.metric == "awardee_count" or "awardee" in query.group_by):
        st.caption("L’archivio 2023 non include importi di aggiudicazione e dettagli degli aggiudicatari.")
    return result


def show_analysis_slot(layout: AnacLayout, data: AnacData, scope: AnacScope) -> list[NetworkSelection]:
    analysis = layout.analysis
    spec = layout.charts.get(ANALYSIS_SLOT)
    if not analysis and not spec:
        return []

    st.subheader("Analisi e frequenza acquisti")
    defaults: AnacScope = {}
    visible_labels = {}
    if spec:
        if not (result := show_anac_aggregate(ANALYSIS_SLOT, spec, data, scope)):
            return []
        chart_scope = query_scope(data, scope, spec.query.filters)
        if result.cost_center:
            chart_scope["cost_center"] = (result.cost_center,)
        lots = data.select(data.year_scope(chart_scope), chart_scope)
        defaults = chart_scope
        visible_labels = {
            dimension: {keys[index] for keys, value in result.rows if value is not None}
            for index, dimension in enumerate(spec.query.group_by) if dimension in {"cost_center", "awardee"}
        }
    elif analysis in {"coordination", "procedures"}:
        st.caption("ANAC · Lotti pubblicati nel 2024–2025")
        source = [lot for lot in data.modern if lot.publication_year in (2024, 2025)]
        if not source:
            st.info("L’export ANAC non contiene lotti pubblicati nel 2024–2025.")
            return []
        render = show_anac_coordination if analysis == "coordination" else show_anac_procedure_insight
        lots = render(source) or ()
        if analysis == "procedures":
            defaults["cost_center"] = tuple({lot.cost_center for lot in lots})
    elif analysis == "supplier_teams":
        ranking = layout.supplier_team_query
        if ranking:
            try:
                team_scope = query_scope(data, scope, ranking.filters)
            except QueryError as error:
                st.info(str(error))
                return []
            if ranking.filters:
                filters = [
                    f"{ANAC_DIMENSIONS[item.dimension]} · " + ", ".join(
                        data.names[value] if item.dimension == "awardee" else anac_dimension_label(item.dimension, value)
                        for value in team_scope[item.dimension]
                    )
                    for item in ranking.filters if team_scope[item.dimension]
                ]
                if filters:
                    st.caption("Filtri della richiesta · " + " · ".join(filters))
        else:
            team_scope = {}
        if not any(team_scope.get(dimension) for dimension in ANAC_TIME):
            st.caption("ANAC · Lotti pubblicati nel 2024–2025")
        elif team_scope.get("quarter"):
            st.caption("Trimestri di pubblicazione · " + ", ".join(map(display_period, team_scope["quarter"])))
        else:
            st.caption("Anni di pubblicazione · " + ", ".join(team_scope["year"]))
        team_lots = supplier_team_lots(data, team_scope)
        teams = rank_supplier_teams(
            data, team_lots, ranking.sort_by if ranking else "procedure_count", team_scope.get("awardee", ()),
        )
        lots = show_supplier_teams(
            team_lots, data.names, teams[:ranking.top_n] if ranking else teams,
            widget_key="anac_analysis_pair", show_ranking=bool(ranking),
        )
    elif analysis == "supplier_comparison":
        lots = show_supply_comparisons(embedded=True) or ()
        defaults["awardee"] = tuple({provider for lot in lots for provider in data.links.get(lot.cig, ())})
    elif analysis == "smartcig":
        show_smartcig_frequency()
        st.caption("I record SmartCIG non sono collegati alle bolle della rete ANAC.")
        return []
    elif analysis == "pilot":
        purchases = show_purchase_pilot(embedded=True) or ()
        cigs = {lot.cig for lot in purchases}
        lots = [lot for lot in [*data.historical, *data.modern] if lot.cig in cigs]
        if purchases:
            st.caption("I collegamenti con la rete ANAC si basano sui CIG presenti in entrambi gli export.")
        defaults["awardee"] = tuple(lot.provider for lot in purchases if lot.provider in data.names)
    else:
        source = [*data.historical, *data.modern]
        years = scope.get("year", ())
        if years:
            source = [lot for lot in source if str(lot.publication_year) in years]
        lots = data.select(source, scope)
        if not lots:
            st.info("Nessun lotto corrisponde ai filtri dello storico ANAC.")
            return []
        labels = {
            period: display_period(period_key(period)) for period in quarter_range(source, tuple(map(int, years)))
            if not scope.get("quarter") or period_key(period) in scope["quarter"]
        }
        st.caption("CIG ordinari · Procedure e lotti per trimestre di pubblicazione")
        if analysis == "frequency_heatmap":
            if selected_lots := show_cig_center_heatmap(lots, labels, embedded=True):
                lots = selected_lots
                defaults["cost_center"] = tuple({lot.cost_center for lot in lots})
        else:
            by_quarter = defaultdict(list)
            for lot in lots:
                by_quarter[publication_quarter(lot)].append(lot)
            show_cig_quarter_chart(by_quarter, labels)

    centers = sorted({lot.cost_center for lot in lots if lot.cost_center.strip()}, key=str.casefold)
    providers = sorted(
        {provider for lot in lots for provider in data.links.get(lot.cig, ())},
        key=lambda provider: (data.names[provider].casefold(), provider),
    )
    if "cost_center" in visible_labels:
        centers = [center for center in centers if center in visible_labels["cost_center"]]
    if "awardee" in visible_labels:
        providers = [provider for provider in providers if data.names[provider] in visible_labels["awardee"]]
    if spec and defaults.get("awardee"):
        providers = [provider for provider in providers if provider in defaults["awardee"]]
    if not centers and not providers:
        return []
    st.caption("Seleziona i centri di costo o gli aggiudicatari da evidenziare nella rete.")
    focus = []
    for kind, options, label, format_func in (
        ("cost_center", centers, "Centri di costo da evidenziare", cost_center_label),
        ("awardee", providers, "Aggiudicatari da evidenziare", data.names.__getitem__),
    ):
        if options:
            initial = tuple(key for key in options if key in defaults.get(kind, ()))
            selected = st.multiselect(
                label, options, default=initial, format_func=format_func,
                key=f"analysis_focus_{analysis or 'aggregate'}_{kind}_{hash(initial)}",
            )
            focus.extend(NetworkSelection(kind, key) for key in selected)
    return focus


def show_procurement() -> None:
    st.html(ROOT / "anac_dashboard.css")
    try:
        modern = cached_procurement(file_version(ANAC_FILE))
        historical = cached_procurement(file_version(HISTORICAL_CIG_FILE)) if HISTORICAL_CIG_FILE.exists() else []
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare i dati ANAC. {error}")
        return
    all_lots = historical + modern
    if not all_lots:
        st.info("L’export ANAC non contiene lotti.")
        return

    pairs = {}
    try:
        awardee_version = file_version(AWARDEES_FILE)
        links, names = cached_awardees(awardee_version)
    except (OSError, ValueError, csv.Error) as error:
        st.warning(f"Impossibile caricare gli aggiudicatari ANAC. {error}")
        links, names = {}, {}
    else:
        try:
            pairs = cached_winning_pairs(awardee_version, {lot.cig for lot in modern if lot.outcome == "AGGIUDICATA"})
        except (OSError, ValueError, csv.Error) as error:
            st.warning(f"Impossibile caricare le coppie di aggiudicatari ANAC. {error}")

    linked_providers = {provider_id for lot in all_lots for provider_id in links.get(lot.cig, ())}
    cpv_labels = {lot.cpv_code: lot.cpv for lot in all_lots if lot.cpv_code}
    with st.sidebar:
        st.header("Filtri appalti ANAC")
        years = st.multiselect(
            "Anno di pubblicazione", sorted({lot.publication_year for lot in all_lots}),
            placeholder="Dal 2024", key="anac_year",
        )
        selected_period = st.selectbox(
            "Trimestre di pubblicazione", list(map(period_key, quarter_range(all_lots, years))), index=None,
            format_func=display_period, placeholder="Tutti i trimestri", key="anac_period",
        )
        center = st.selectbox(
            "Centro di costo", sorted({lot.cost_center for lot in all_lots}, key=str.casefold),
            index=None, format_func=cost_center_label, placeholder="Tutti i centri", key="anac_center",
        )
        contract_types = st.multiselect(
            "Tipo di contratto", sorted({lot.contract_type for lot in all_lots}),
            placeholder="Tutti i tipi", key="anac_type",
        )
        categories = st.multiselect(
            "Categoria CPV", sorted({lot.category for lot in all_lots}),
            placeholder="Tutte le categorie", key="anac_category",
        )
        cpv = st.selectbox(
            "Codice CPV prevalente", sorted(cpv_labels, key=lambda code: (cpv_labels[code].casefold(), code)),
            index=None, format_func=lambda code: f"{cpv_labels[code]} · {code}",
            placeholder="Tutti i codici", key="anac_cpv",
        )
        awarded_only = st.checkbox("Solo lotti segnati come aggiudicati", key="anac_awarded")
        awardee = st.selectbox(
            "Aggiudicatario",
            sorted(linked_providers, key=lambda provider_id: names[provider_id].casefold()),
            index=None, format_func=names.get, placeholder="Tutti gli aggiudicatari", key="anac_awardee",
        )
        measure = st.radio(
            "Valore delle categorie", tuple(ANAC_MEASURES), format_func=ANAC_MEASURES.get, key="anac_measure",
        )
    scope: AnacScope = {}
    if years:
        scope["year"] = tuple(map(str, years))
    if selected_period:
        scope["quarter"] = (selected_period,)
    if center is not None:
        scope["cost_center"] = (center,)
    if contract_types:
        scope["contract_type"] = tuple(contract_types)
    if categories:
        scope["category"] = tuple(categories)
    if cpv is not None:
        scope["cpv"] = (cpv,)
    if awarded_only:
        scope["outcome"] = ("AGGIUDICATA",)
    if awardee is not None:
        scope["awardee"] = (awardee,)
    data = AnacData(modern, historical, links, names, pairs)
    year_scope = data.year_scope(scope)
    periods = [
        period for period in quarter_range(year_scope, years)
        if selected_period is None or period_key(period) == selected_period
    ] if year_scope else []
    lots = data.select(year_scope, scope)
    layout = st.session_state.get("anac_layout", AnacLayout())
    selection = None
    clicked = st.session_state.get("anac_network", {}).get("selection")
    if NETWORK not in layout.charts and isinstance(clicked, dict):
        kind, key = clicked.get("kind"), clicked.get("key")
        if kind in ("awardee", "category", "cost_center") and isinstance(key, str):
            candidate = NetworkSelection(kind, key)
            visible_lots, visible_awardee = network_lots(lots, links, awardee, layout.network_view)
            if selected_network_lots(visible_lots, links, visible_awardee, layout.network_view, candidate):
                selection = candidate
    network_position = st.container()
    analysis_position = st.container(key="anac_analysis_slot")
    progress = analysis_position.empty()
    usage_path = Path(os.getenv("ANAC_USAGE_DB") or ROOT / ".anac-usage.sqlite3")
    commentary_usage_path = usage_path if os.getenv("OPENAI_API_KEY") else None
    with anac_assistant_window():
        layout = show_anac_assistant(data, scope, layout, selection, periods, progress, usage_path)
        usage_position = st.container()
    if not lots:
        network_position.info("Nessun lotto corrisponde ai filtri ANAC.")
        with analysis_position:
            show_analysis_slot(layout, data, scope)
        progress.empty()
        for chart_id, spec in layout.charts.items():
            if chart_id != ANALYSIS_SLOT:
                show_anac_aggregate(chart_id, spec, data, scope)
        with usage_position:
            show_anac_usage(usage_path)
        return

    st.subheader("Appalti in cifre")
    award_amounts = [lot.award_amount for lot in lots if lot.award_amount is not None]
    count, value, awards = st.columns(3)
    count.metric("Lotti pubblicati", italian_number(len(lots)))
    value.metric("Valore dei lotti", euro(sum(lot.lot_amount for lot in lots)))
    awards.metric("Importi di aggiudicazione disponibili", euro(sum(award_amounts)) if award_amounts else "—")
    st.caption(
        f"Importo di aggiudicazione presente per {italian_number(len(award_amounts))} "
        f"lotti su {italian_number(len(lots))}. Totali mostrati al centesimo."
    )
    if any(lot.publication_year == 2023 for lot in lots):
        st.caption("Per i lotti del 2023 l’export non include i dettagli degli aggiudicatari.")
    counts = awardee_counts(lots, links, awardee)
    last_publication = max(lot.published_on for lot in year_scope)
    with analysis_position:
        analysis_focus = show_analysis_slot(layout, data, scope)
    network_view = layout.network_view
    if any(target.kind == "cost_center" for target in analysis_focus) and not network_view.show_cost_centers:
        network_view = replace(network_view, show_cost_centers=True)
    with network_position:
        if NETWORK in layout.charts:
            show_anac_aggregate(NETWORK, layout.charts[NETWORK], data, scope)
        else:
            show_procurement_chart(
                lots, counts, names, layout.network_measure or measure, links, awardee, periods,
                last_publication, network_view, selection, layout.network_detail, analysis_focus,
                usage_path=commentary_usage_path,
            )
    progress.empty()
    for chart_id, spec in layout.charts.items():
        if chart_id not in {NETWORK, ANALYSIS_SLOT}:
            show_anac_aggregate(chart_id, spec, data, scope)
    with st.container(border=True):
        show_expense_treemap(lots, measure, usage_path=commentary_usage_path)
    with usage_position:
        show_anac_usage(usage_path)
    with st.container(key="anac_awardee_section"):
        show_awardee_categories(lots, counts, links, names)
    details = st.container(key="anac_lot_section")
    details.subheader("Dettaglio dei lotti")
    details.dataframe(
        [
            {
                "CIG": lot.cig,
                "Pubblicazione": lot.published_on,
                "Oggetto del lotto": lot.title,
                "Tipo di contratto": lot.contract_type,
                "Categoria CPV": lot.category,
                "Aggiudicatari": ", ".join(sorted(names[key] for key in links.get(lot.cig, ()))),
                "Valore del lotto (€)": float(lot.lot_amount),
                "Aggiudicazione (€)": float(lot.award_amount) if lot.award_amount is not None else None,
                "Esito": lot.outcome,
                "Procedura": lot.procedure,
                "Centro di costo": lot.cost_center,
                "CPV prevalente": lot.cpv,
                "Codice CPV": lot.cpv_code,
            }
            for lot in sorted(lots, key=lambda lot: lot.published_on, reverse=True)
        ],
        column_config={
            "Valore del lotto (€)": st.column_config.NumberColumn(format="%.2f"),
            "Aggiudicazione (€)": st.column_config.NumberColumn(
                format="%.5f", help="Cella vuota quando l’importo non è disponibile nella fonte.",
            ),
        },
        hide_index=True,
        width="stretch",
    )


def show_anac_coordination(lots: Sequence[ProcurementLot]) -> Sequence[ProcurementLot] | None:
    st.markdown("#### Dove coordinare gli acquisti")
    st.caption("Affidamenti diretti aggiudicati, per categoria CPV e trimestre di pubblicazione.")
    by_category: dict[str, dict[tuple[int, int], list[ProcurementLot]]] = defaultdict(lambda: defaultdict(list))
    for lot in lots:
        if (
            lot.procedure == "AFFIDAMENTO DIRETTO" and lot.outcome == "AGGIUDICATA"
            and lot.cost_center.strip() and lot.cpv_code not in {"", "99999999"}
        ):
            by_category[lot.cpv_code][publication_quarter(lot)].append(lot)

    quarter_input = "insights_coordination_period"
    if not by_category:
        st.session_state.pop("insights_cpv", None)
        st.session_state.pop(quarter_input, None)
        st.info("Nessun affidamento diretto aggiudicato con un codice CPV nel perimetro selezionato.")
        return

    center_counts = {
        cpv: {period: len({lot.cost_center for lot in rows}) for period, rows in quarters.items()}
        for cpv, quarters in by_category.items()
    }
    codes = sorted(by_category, key=lambda code: (-max(center_counts[code].values()), code))
    labels = {code: next(iter(by_category[code].values()))[0].cpv.capitalize() for code in codes}
    if st.session_state.get("insights_cpv") not in by_category:
        # Set the new value explicitly so the existing browser widget updates on rerun.
        st.session_state["insights_cpv"] = codes[0]
        st.session_state.pop(quarter_input, None)
    cpv = st.selectbox(
        "Categoria da esaminare", codes, format_func=lambda code: f"{labels[code]} · {code}", key="insights_cpv",
        help="Codici CPV degli affidamenti diretti aggiudicati nel perimetro selezionato.",
        on_change=lambda: st.session_state.pop(quarter_input, None),
    )
    counts = center_counts[cpv]
    lots_by_period = by_category[cpv]
    peak = max(counts, key=lambda period: (counts[period], len(lots_by_period[period]), period))
    quarters = sorted(lots_by_period, reverse=True)
    quarter = st.session_state.get(quarter_input)
    if quarter not in lots_by_period:
        quarter = peak
        st.session_state[quarter_input] = quarter
    quarter_lots = lots_by_period[quarter]
    quarter_label = display_period(period_key(quarter))
    st.markdown(
        f"**{labels[cpv]}.** **{italian_number(len(quarter_lots))} lotti** pubblicati nel **{quarter_label}** da "
        f"**{italian_number(counts[quarter])} centri di costo** risultano aggiudicati. "
        f"Valore dei lotti: **{euro(sum(lot.lot_amount for lot in quarter_lots))}**."
    )

    periods = quarter_range(lots, ())
    records = [
        {
            "periodo": period_key(period), "trimestre": display_period(period_key(period)),
            "centri": counts.get(period, 0), "selezionato": period == quarter,
        }
        for period in periods
    ]
    quarter_selection = alt.selection_point(
        name="coordination_quarter", fields=["periodo"], toggle=False, clear=False,
    )
    base = alt.Chart(alt.Data(values=records), description="Centri di costo per trimestre di pubblicazione").encode(
        x=alt.X("trimestre:O", sort=[row["trimestre"] for row in records], title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("centri:Q", title="Centri di costo", axis=alt.Axis(tickMinStep=1),
                scale=alt.Scale(domain=[0, counts[peak] + 1])),
        tooltip=[alt.Tooltip("trimestre:O", title="Trimestre"), alt.Tooltip("centri:Q", title="Centri di costo")],
    )
    bars = base.mark_bar(cursor="pointer").encode(
        opacity=alt.condition(alt.datum.selezionato, alt.value(1), alt.value(0.55)),
    ).add_params(quarter_selection)
    values = base.mark_text(dy=-7).encode(text=alt.Text("centri:Q", format="d"))
    # Reset the chart's click selection when either control picks another quarter.
    chart_key = f"insights_coordination_{cpv}_{period_key(quarter)}"
    periods_by_key = {period_key(period): period for period in quarters}

    def select_quarter() -> None:
        selected = st.session_state[chart_key]["selection"].get("coordination_quarter", [])
        if selected and (period := periods_by_key.get(selected[0]["periodo"])) is not None:
            st.session_state[quarter_input] = period

    st.caption("Clicca una barra per vedere i centri di costo e i lotti del trimestre.")
    st.altair_chart(
        (bars + values).properties(height=220), width="stretch", key=chart_key,
        on_select=select_quarter, selection_mode="coordination_quarter",
    )
    st.markdown("##### Verifica i centri e i lotti")
    st.selectbox(
        "Trimestre di pubblicazione", quarters,
        format_func=lambda period: display_period(period_key(period)), key=quarter_input,
    )
    st.dataframe(
        [
            {"Centro di costo": lot.cost_center, "CIG": lot.cig, "Oggetto del lotto": lot.title,
             "Valore del lotto (€)": float(lot.lot_amount)}
            for lot in sorted(quarter_lots, key=lambda lot: (lot.cost_center, lot.cig))
        ],
        column_config={"Valore del lotto (€)": st.column_config.NumberColumn(format="%.2f")},
        hide_index=True, width="stretch",
    )
    if counts[quarter] > 1:
        st.markdown(
            "**Decisione da valutare.** Confrontare i capitolati e le scadenze dei centri "
            "prima di valutare un acquisto congiunto. Un codice CPV può comprendere esigenze diverse."
        )
    else:
        st.caption("In questo trimestre il codice CPV compare in un solo centro di costo nel perimetro selezionato.")
    return quarter_lots


def show_anac_procedure_insight(lots: Sequence[ProcurementLot]) -> Sequence[ProcurementLot] | None:
    st.markdown("#### Quante procedure gestire")
    centers = sorted({lot.cost_center for lot in lots if lot.cost_center.strip()}, key=str.casefold)
    if not centers:
        st.info("Nessun centro di costo indicato nell’export.")
        return

    procedures: dict[str, list[ProcurementLot]] = defaultdict(list)
    for lot in lots:
        if lot.procedure_id:
            procedures[lot.procedure_id].append(lot)
    by_center: dict[str, dict[str, list[ProcurementLot]]] = {center: {} for center in centers}
    for identifier, rows in procedures.items():
        names = {lot.cost_center for lot in rows}
        if len(names) == 1 and (center := rows[0].cost_center) in by_center:
            by_center[center][identifier] = rows

    # Open on the largest comparison that can use the same lot count on both sides.
    eligible_centers = {}
    for center, groups in by_center.items():
        sizes = [len(rows) for rows in groups.values()]
        largest = max(sizes, default=0)
        if 1 < largest <= sizes.count(1):
            eligible_centers[center] = largest
    if not eligible_centers:
        st.info("Nessun centro di costo ha dati sufficienti per un confronto con lo stesso numero di lotti.")
        return

    center_input = "insights_procedure_center"
    options = list(eligible_centers)
    default_center = max(options, key=eligible_centers.__getitem__)
    if st.session_state.get(center_input, default_center) not in eligible_centers:
        st.session_state.pop(center_input, None)
    center = st.selectbox(
        "Centro di costo", options, index=options.index(default_center), key=center_input,
        help="Sono inclusi i centri con abbastanza gare a lotto unico per confrontare lo stesso numero di lotti.",
    )
    groups = by_center[center]
    unassigned = sum(lot.cost_center == center and not lot.procedure_id for lot in lots)
    if unassigned:
        st.caption(f"Lotti senza numero di gara: {italian_number(unassigned)}.")
    ordered = sorted(groups, key=lambda identifier: (-len(groups[identifier]), identifier))
    largest_lots = groups[ordered[0]]
    single_lots = [rows[0] for rows in groups.values() if len(rows) == 1]
    first_publication = date.fromisoformat(min(lot.published_on for lot in largest_lots)[:10])
    comparison_lots = sorted(
        single_lots,
        key=lambda lot: (abs((date.fromisoformat(lot.published_on[:10]) - first_publication).days), lot.cig),
    )[:len(largest_lots)]
    comparison = []
    for label, rows, procedure_count in (
        ("Gara multilotto", largest_lots, 1),
        ("Gare con un lotto nel perimetro", comparison_lots, len(comparison_lots)),
    ):
        value = sum(lot.lot_amount for lot in rows)
        comparison.append({
            "gruppo": label, "lotti": len(rows), "procedure": procedure_count,
            "valore": float(value), "etichetta": euro(value),
            "asse": f"{label}|{italian_number(len(rows))} lotti",
        })
    st.caption("Tra le gare con un lotto nel perimetro, il confronto usa quelle pubblicate più vicino alla gara multilotto.")
    base = alt.Chart(alt.Data(values=comparison), description="Valore dei lotti per gruppo di procedure").encode(
        x=alt.X(
            "asse:N", title=None, sort=[row["asse"] for row in comparison],
            axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')"),
        ),
        y=alt.Y(
            "valore:Q", title="Valore pubblicato dei lotti (€)",
            scale=alt.Scale(zero=True, domainMax=max(1, max(row["valore"] for row in comparison) * 1.15)),
        ),
        tooltip=[
            alt.Tooltip("gruppo:N", title="Gruppo"), alt.Tooltip("procedure:Q", title="Procedure"),
            alt.Tooltip("lotti:Q", title="Lotti"), alt.Tooltip("etichetta:N", title="Valore pubblicato"),
        ],
    )
    bars = base.mark_bar(size=44)
    values = base.mark_text(dy=-8).encode(text="etichetta:N")
    st.altair_chart((bars + values).properties(height=360), width="stretch")
    st.caption(
        "Il confronto può includere acquisti e tipi di procedura diversi. "
        "Per stimare il risparmio servono acquisti comparabili e prezzi unitari."
    )

    with st.expander("Verifica il numero di gara e i lotti"):
        selected = st.selectbox(
            "Numero di gara", ordered, key="insights_procedure",
            format_func=lambda identifier: f"{identifier} · {len(groups[identifier])} lotti",
        )
        procedure_lots = groups[selected]
        st.write(procedure_lots[0].procedure_title or procedure_lots[0].title)
        st.dataframe(
            [
                {"CIG": lot.cig, "Oggetto del lotto": lot.title, "Tipo di procedura": lot.procedure,
                 "Valore del lotto (€)": float(lot.lot_amount)}
                for lot in procedure_lots
            ],
            column_config={"Valore del lotto (€)": st.column_config.NumberColumn(format="%.2f")},
            hide_index=True, width="stretch",
        )
    with st.expander("Verifica le gare con un lotto nel perimetro"):
        st.dataframe(
            [
                {"Numero di gara": lot.procedure_id, "CIG": lot.cig, "Pubblicazione": lot.published_on[:10],
                 "Oggetto del lotto": lot.title, "Tipo di procedura": lot.procedure,
                 "Valore del lotto (€)": float(lot.lot_amount)}
                for lot in comparison_lots
            ],
            column_config={"Valore del lotto (€)": st.column_config.NumberColumn(format="%.2f")},
            hide_index=True, width="stretch",
        )
    return [*largest_lots, *comparison_lots]


def show_supplier_teams(
    lots: dict[str, ProcurementLot], names: dict[str, str], teams: Sequence[SupplierTeam],
    *, widget_key: str, show_ranking: bool = False,
) -> Sequence[ProcurementLot]:
    st.caption("Per ogni coppia capofila–membro, confronta i lotti vinti insieme e le procedure distinte.")
    if not teams:
        st.info("Nessuna coppia osservata su più lotti.")
        return []
    if show_ranking:
        st.dataframe(
            [{"Capofila": names[team.pair[0]], "Membro": names[team.pair[1]],
              "Lotti vinti insieme": team.lot_count, "Procedure distinte": team.procedure_count}
             for team in teams],
            hide_index=True, width="stretch",
        )
    by_pair = {team.pair: team for team in teams}
    if st.session_state.get(widget_key) not in by_pair:
        st.session_state.pop(widget_key, None)
    pair = st.selectbox(
        "Capofila / membro", tuple(by_pair), key=widget_key,
        format_func=lambda pair: f"{names[pair[0]]} / {names[pair[1]]}",
    )
    team = by_pair[pair]
    st.markdown(
        f"Questa coppia ha vinto insieme **{italian_number(team.lot_count)} lotti** "
        f"in **{italian_number(team.procedure_count)} procedure**."
    )
    team_lots = [lots[cig] for cig in team.cigs]
    st.dataframe(
        [{"CIG": lot.cig, "Numero di gara": lot.procedure_id, "Oggetto del lotto": lot.title} for lot in team_lots],
        hide_index=True, width="stretch",
    )
    return team_lots


def reset_insight_selection() -> None:
    st.session_state.pop("insight_plot_candidate", None)
    st.session_state.pop("insight_plot_selection", None)
    st.session_state.pop("insight_selection_commentary", None)
    st.session_state["insight_selection_revision"] = st.session_state.get("insight_selection_revision", 0) + 1


def reset_insight_view(all_years: list[int]) -> None:
    st.session_state["insight_years"] = all_years
    st.session_state["insight_treemap_group"] = "Categoria CPV"
    st.session_state["insight_prompt"] = ""
    st.session_state.pop("insight_scope_key", None)
    for group in ("category", "center"):
        st.session_state[f"insight_treemap_{group}_detail"] = None
        revision_key = f"insight_treemap_{group}_revision"
        st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1


def insight_selected_indices(rows: list[dict], state: dict) -> tuple[int, ...]:
    brush = state.get("insight_area", {})
    if brush:
        def matches(row: dict) -> bool:
            for field, selected in brush.items():
                value = row.get(field)
                if (isinstance(value, (int, float)) and len(selected) == 2
                        and all(isinstance(bound, (int, float)) for bound in selected)):
                    if not min(selected) <= value <= max(selected):
                        return False
                elif value is None or value not in selected:
                    return False
            return True

        return tuple(index for index, row in enumerate(rows) if matches(row))
    selected = {point.get("_plot_row") for point in state.get("insight_marks", [])}
    return tuple(index for index in range(len(rows)) if index in selected)


def format_insight_value(value: Decimal | float | int, unit: str, *, signed: bool = False) -> str:
    sign = "+" if signed and value > 0 else ""
    if unit == "EUR":
        return f"{sign}{euro(value)}"
    places = {"percent": 2, "points": 2, "score": 3}.get(unit, 0)
    suffix = {"percent": "%", "points": " p.p.", "days": " gg"}.get(unit, "")
    return f"{sign}{italian_number(value, places)}{suffix}"


def insight_selection_comparison(view: InsightView, plot: DisplayedPlot, index: int, unit: str) -> str:
    evidence = view.evidence
    keys, value = evidence.rows[index]
    time_dimensions = ANAC_TIME.intersection(evidence.dimensions)
    if len(time_dimensions) == 1:
        dimension, = time_dimensions
        axis = evidence.dimensions.index(dimension)
        period = keys[axis]
        year = int(period[:4])
        if dimension == "quarter":
            quarter = int(period[-1])
            previous = f"{year}-T{quarter - 1}" if quarter > 1 else f"{year - 1}-T4"
            if {period, previous} & evidence.partial_quarters:
                return ""
        else:
            previous = str(year - 1)
        baseline = dict(evidence.rows).get((*keys[:axis], previous, *keys[axis + 1:]))
        if baseline is not None:
            change = format_insight_value(value - baseline, "points" if unit == "percent" else unit, signed=True)
            return f"Differenza rispetto a {insight_dimension_label(dimension, previous)} · {change}"
        return ""
    if time_dimensions or not keys:
        return ""

    peers = [other for group, other in evidence.rows if other is not None
             and (plot.kind != "heatmap" or group[0] == keys[0])]
    details = []
    if len(peers) > 1:
        rank = 1 + sum(other > value for other in peers)
        scope = f" per {plot.rows[index][0]}" if plot.kind == "heatmap" else ""
        details.append(f"{rank}º posto su {len(peers)} gruppi visibili{scope}")
    if evidence.additive and not evidence.omitted:
        values = [other for _, other in evidence.rows if other is not None]
        total = sum(values)
        if len(values) > 1 and total > 0 and min(values) >= 0:
            share = format_insight_value(Decimal(value) * 100 / Decimal(total), "percent")
            label = "totale disponibile nel perimetro" if evidence.missing else "totale nel perimetro"
            details.append(f"{share} del {label}")
    return " · ".join(details)


def summarize_selection(view: InsightView, plot: DisplayedPlot, selection: PlotSelection) -> tuple[str, str]:
    indices = sorted({index for index in selection.row_indices if 0 <= index < len(plot.rows)})
    if selection.plot_id != plot.plot_id or not indices:
        return "", ""

    if len(indices) > 1:
        ranges = []
        for column, (label, unit) in enumerate(plot.measures.items(), start=len(plot.dimensions)):
            values = [plot.rows[index][column] for index in indices if plot.rows[index][column] is not None]
            if values:
                low, high = format_insight_value(min(values), unit), format_insight_value(max(values), unit)
                ranges.append(f"{label} · {low}" if low == high else f"{label} · da {low} a {high}")
                if not plot.pairs and view.evidence.additive and len(values) == len(indices):
                    ranges.append(f"Totale selezione · {format_insight_value(sum(values), unit)}")
        label = "coppie selezionate" if plot.pairs else "elementi selezionati"
        return f"{italian_number(len(indices))} {label}", " · ".join(ranges) or "Valori non disponibili"

    index = indices[0]
    if plot.pairs:
        score, gap, left, right = plot.pairs[index]
        date_label, = (label for label, unit in plot.measures.items() if unit == "days")
        return (f"CIG {left.cig} · CIG {right.cig}",
                f"{date_label} · {italian_number(gap)} · Similarità coseno · {format_insight_value(score, 'score')}")

    *groups, value = plot.rows[index]
    label, = plot.measures
    unit = plot.measures[label]
    display = format_insight_value(value, unit) if value is not None else "Valore non disponibile"
    summary = " · ".join((*map(str, groups), label, display))
    if plot.kind == "metric":
        return summary, " · ".join((*view.scope_labels, f"{italian_number(len(view.evidence.lots))} lotti nel perimetro"))
    return summary, insight_selection_comparison(view, plot, index, unit) if value is not None else ""


def set_insight_plot_candidate(plot_id: str, indices: Sequence[int]) -> None:
    if indices:
        st.session_state["insight_plot_candidate"] = PlotSelection(plot_id, tuple(indices))
    elif (previous := st.session_state.get("insight_plot_candidate")) and previous.plot_id == plot_id:
        st.session_state.pop("insight_plot_candidate", None)


def show_selection_records(lots: Sequence[ProcurementLot], pairs: Sequence[dict] = ()) -> None:
    with st.expander(f"Dati della selezione · {italian_number(len(lots))} lotti distinti"):
        procedures = len({lot.procedure_id for lot in lots if lot.procedure_id})
        awards = sum(lot.award_amount is not None for lot in lots)
        st.caption(f"{italian_number(procedures)} procedure con numero di gara · "
                   f"Importi di aggiudicazione disponibili per {italian_number(awards)} lotti su "
                   f"{italian_number(len(lots))}")
        if pairs:
            st.caption("Coppie selezionate")
            st.dataframe(pairs, hide_index=True)
        st.dataframe(
            [{**selection_lot_metadata(lot), "Oggetto del lotto": lot.title,
              "Valore del lotto (€)": float(lot.lot_amount), "Importo di aggiudicazione (€)": (
                  float(lot.award_amount) if lot.award_amount is not None else None
              )} for lot in lots],
            hide_index=True,
            column_order=("CIG", "Oggetto del lotto", "Numero di gara", "Tipo di procedura", "Centro di costo",
                          "Codice CPV", "Categoria CPV", "Esito", "Pubblicazione", "Aggiudicazione",
                          "Valore del lotto (€)", "Importo di aggiudicazione (€)"),
            column_config={label: st.column_config.NumberColumn(format="%.2f")
                           for label in ("Valore del lotto (€)", "Importo di aggiudicazione (€)")},
        )


def show_selection_commentary(
    usage_path: Path, page: str, widget_key: str, selection_key: PlotSelection | str,
    request: Callable[[OpenAI, TurnUsage], str],
) -> None:
    state_key = "anac_selection_commentary" if page == "Appalti ANAC" else "insight_selection_commentary"
    cache = st.session_state.setdefault(state_key, {})
    cache_key = (SELECTION_GUIDE, widget_key, selection_key)
    if cache_key not in cache:
        started = datetime.now(UTC)
        usage = TurnUsage()
        commentary = None
        try:
            with st.spinner("Cerco un confronto per la selezione…"), OpenAI(max_retries=0) as client:
                commentary = request(client, usage)
        except (OpenAIError, ValueError):
            logger.warning("ANAC selection commentary unavailable", exc_info=True)
        cache[cache_key] = commentary
        if len(cache) > 24:
            cache.pop(next(iter(cache)))
        try:
            save_usage(usage_path, started, MODEL, commentary is not None, usage, view=page)
        except sqlite3.Error:
            logger.exception("Could not save ANAC selection commentary usage")
    if commentary := cache[cache_key]:
        st.caption("Commento AI")
        st.text(commentary)
    else:
        st.caption("Commento sulla selezione non disponibile.")
        st.button("Riprova", key=f"insight_commentary_retry_{widget_key}",
                  on_click=cache.pop, args=(cache_key, None))


def show_appalti_selection(
    widget_key: str, label: str, selected_lots: Sequence[ProcurementLot], visible_lots: Sequence[ProcurementLot],
    context: dict, usage_path: Path | None,
) -> None:
    selected = tuple({lot.cig: lot for lot in selected_lots}.values())
    with st.container(border=True):
        st.text(label)
        commentary_slot = st.container() if usage_path is not None else None
        show_selection_records(selected)
    if commentary_slot is not None:
        visible = {lot.cig: lot for lot in visible_lots}
        awards = [lot.award_amount for lot in visible.values() if lot.award_amount is not None]
        payload = selection_commentary_payload(
            {**context, "titolo": label, "perimetro_dei_filtri": {
                "lotti_distinti": len(visible),
                "valore_dei_lotti_eur": str(sum(lot.lot_amount for lot in visible.values())),
                "lotti_con_importo_di_aggiudicazione": len(awards),
                "importi_di_aggiudicazione_disponibili_eur": str(sum(awards)) if awards else None,
            }}, selected,
        )
        with commentary_slot:
            show_selection_commentary(usage_path, "Appalti ANAC", widget_key, payload,
                                      lambda client, usage: request_selection_commentary(client, payload, usage))


def show_insight_selection(view: InsightView, plot: DisplayedPlot, usage_path: Path | None) -> None:
    candidate = st.session_state.get("insight_plot_candidate")
    if not candidate or candidate.plot_id != plot.plot_id:
        return
    summary, detail = summarize_selection(view, plot, candidate)
    if not summary:
        return
    lots, context = resolve_plot_selection(view, plot, candidate)
    attached = candidate == st.session_state.get("insight_plot_selection")

    def attach_selection() -> None:
        st.session_state["insight_plot_selection"] = candidate

    with st.container(border=True):
        st.text(summary)
        if detail:
            st.caption(detail)
        commentary_slot = st.container() if usage_path is not None else None
        if lots:
            show_selection_records(lots, context["groups"] if plot.pairs else ())
        st.button(
            "Selezione aggiunta alla chat" if attached else "Usa selezione in chat",
            key=f"insight_attach_{plot.plot_id}", on_click=attach_selection,
            type="primary" if attached else "secondary", icon=":material/check:" if attached else None,
        )
    if commentary_slot is not None:
        with commentary_slot:
            show_selection_commentary(
                usage_path, "Analisi ANAC", plot.plot_id, candidate,
                lambda client, usage: explain_plot_selection(
                    client, view, plot, candidate, (summary, detail), usage, selected_lots=lots,
                ),
            )


def show_selectable_insight_chart(
    chart: alt.Chart, plot_id: str, rows: list[dict], *, brush_axes: list[str],
) -> None:
    revision = st.session_state.get("insight_selection_revision", 0)
    chart_key = f"insight_{plot_id}_{revision}"
    marks = alt.selection_point(name="insight_marks", fields=["_plot_row"], clear="dblclick")
    area = alt.selection_interval(
        name="insight_area", encodings=brush_axes,
        clear="click[event.item && event.item.datum && isValid(event.item.datum._plot_row)], dblclick",
        translate=False, zoom=False,
    )
    indexed = [{**row, "_plot_row": index} for index, row in enumerate(rows)]
    chart = chart.properties(
        data=alt.Data(values=indexed), usermeta={"embedOptions": {"renderer": "svg"}},
    ).add_params(marks, area)

    def select_marks() -> None:
        set_insight_plot_candidate(plot_id, insight_selected_indices(rows, st.session_state[chart_key].selection))

    st.altair_chart(
        chart, width="stretch", key=chart_key, on_select=select_marks,
        selection_mode=["insight_marks", "insight_area"],
    )


def show_insight_result(result: InsightResult, *, usage_path: Path | None = None) -> None:
    st.caption(" · ".join((*result.scope_labels, f"{italian_number(len(result.lots))} lotti nel perimetro")))
    if result.lots:
        st.caption(f"Pubblicazioni dal {min(lot.published_on for lot in result.lots)} "
                   f"al {max(lot.published_on for lot in result.lots)}")
    if result.message:
        st.info(result.message)
    elif not result.findings:
        st.info("L’analisi non ha individuato risultati da approfondire per questi lotti.")
    if result.inspected:
        st.caption(f"Record consultati dall’assistente per approfondire gli aggregati: {result.inspected}.")

    views = {view.plot_id: view for view in result.views()}
    if any(view.finding.chart not in {"metric", "table"} for view in views.values()):
        st.caption("Fai clic su un elemento o trascina sul grafico per vedere il dettaglio della selezione.")

    def select_table_rows(plot_id: str, key: str) -> None:
        set_insight_plot_candidate(plot_id, st.session_state[key].selection.rows)

    revision = st.session_state.get("insight_selection_revision", 0)
    for view in views.values():
        finding, evidence = view.finding, view.evidence
        plot = view.plot()
        source = views.get(view.source_plot_id)
        reuses_source = source is not None and source.evidence is evidence
        with st.container(border=True):
            st.markdown(f"#### {finding.title}")
            if source:
                st.caption(f"Grafico di origine · {source.finding.title}")
            if not reuses_source:
                st.write(finding.interpretation)
            caption = [f"{italian_number(len(evidence.lots))} lotti alla base del risultato", evidence.note]
            if view.scope_labels != result.scope_labels:
                caption[:0] = view.scope_labels
            if evidence.omitted:
                caption.append(f"{evidence.omitted} gruppi oltre il limite di visualizzazione")
            award_dates = plot.kind == "award_pairs" or view.pair_table_kind == "award_pairs"
            if award_dates:
                caption.append(f"Date di aggiudicazione per {len(plot.pairs)} coppie su {len(evidence.pairs)}")
            st.caption(" · ".join(filter(None, caption)))
            date_label = "Aggiudicazione" if award_dates else "Pubblicazione"
            days = "Giorni tra le aggiudicazioni" if award_dates else "Giorni"
            pairs = [
                {"CIG 1": left.cig, f"{date_label} 1": left.awarded_on if award_dates else left.published_on,
                 "Centro 1": left.cost_center, "Oggetto 1": left.title,
                 "CIG 2": right.cig, f"{date_label} 2": right.awarded_on if award_dates else right.published_on,
                 "Centro 2": right.cost_center, "Oggetto 2": right.title, days: gap,
                 "Similarità coseno": score}
                for score, gap, left, right in (plot.pairs or evidence.pairs)
            ]
            kind = plot.kind
            if kind == "table":
                rows = [
                    dict(zip(plot.columns, (float(value) if isinstance(value, Decimal) else value for value in row),
                             strict=True))
                    for row in plot.rows
                ]
                formats = {"EUR": "%.2f", "percent": "%.2f", "score": "%.3f", "count": "%d", "days": "%d"}
                table_key = f"insight_{plot.plot_id}_{revision}"
                st.dataframe(
                    rows, hide_index=True, width="stretch", key=table_key, selection_mode="multi-row",
                    on_select=partial(select_table_rows, plot.plot_id, table_key),
                    column_config={label: st.column_config.NumberColumn(format=formats[unit])
                                   for label, unit in plot.measures.items()},
                )
            elif kind == "metric":
                (label, unit), = plot.measures.items()
                value, = plot.rows[0]
                st.metric(label, format_insight_value(value, unit) if value is not None else None)
                expanded = st.session_state.get("insight_plot_candidate") == PlotSelection(plot.plot_id, (0,))
                st.button("Nascondi dettaglio" if expanded else "Mostra dettaglio",
                          key=f"insight_metric_{plot.plot_id}_{revision}",
                          on_click=set_insight_plot_candidate, args=(plot.plot_id, () if expanded else (0,)))
            elif plot.pairs:
                day_scale = alt.Scale(zero=True) if award_dates else alt.Scale(domain=[0, MATCH_DAYS])
                chart = alt.Chart(alt.Data(values=pairs), description=finding.title).mark_circle(
                    size=110, opacity=0.8,
                ).encode(
                    x=alt.X(field=days, type="quantitative", title=days if award_dates else "Giorni tra le pubblicazioni",
                            scale=day_scale),
                    y=alt.Y("Similarità coseno:Q", title="Similarità coseno",
                            scale=alt.Scale(domain=[SIMILARITY_THRESHOLD, 1], nice=False)),
                    tooltip=[alt.Tooltip(field=field, type="nominal") for field in
                             ("CIG 1", "Centro 1", "Oggetto 1", f"{date_label} 1",
                              "CIG 2", "Centro 2", "Oggetto 2", f"{date_label} 2")]
                            + [alt.Tooltip(field=days, type="quantitative"), alt.Tooltip("Similarità coseno:Q", format=".3f")],
                ).properties(height=240)
                show_selectable_insight_chart(chart, plot.plot_id, pairs, brush_axes=["x", "y"])
            else:
                dimensions = list(plot.dimensions)
                fields = list(plot.dimensions.values())
                label, = plot.measures
                rows = [
                    {**dict(zip(fields, row[:-1], strict=True)),
                     label: float(row[-1]) if row[-1] is not None else None}
                    for row in plot.rows
                ]
                if kind in {"line", "heatmap"} and len(dimensions) == 2 and dimensions[1] in ANAC_TIME:
                    dimensions.reverse()
                    fields.reverse()
                sort = {}
                for field, dimension in zip(fields, dimensions):
                    if dimension in ANAC_TIME:
                        index = evidence.dimensions.index(dimension)
                        sort[field] = [insight_dimension_label(dimension, key)
                                       for key in sorted({keys[index] for keys, _ in evidence.rows})]
                if kind == "bar" and len(fields) == 2:
                    rows = [{**row, "Gruppo": " · ".join(row[field] for field in fields)} for row in rows]
                base = alt.Chart(alt.Data(values=rows), description=finding.title).encode(
                    tooltip=[*(alt.Tooltip(field=field, type="nominal") for field in fields),
                             alt.Tooltip(field=label, type="quantitative", format=",.2f" if evidence.money or evidence.percent else ",d")],
                )
                value = {"field": label, "type": "quantitative"}
                if kind == "line":
                    chart = base.mark_line(point=True, invalid="break-paths-show-domains").encode(
                        x=alt.X(field=fields[0], type="ordinal", sort=sort.get(fields[0])), y=alt.Y(**value),
                    )
                    if len(fields) == 2:
                        chart = chart.encode(color=alt.Color(field=fields[1], type="nominal"))
                elif kind == "heatmap":
                    chart = base.mark_rect().encode(
                        x=alt.X(field=fields[0], type="ordinal", sort=sort.get(fields[0])),
                        y=alt.Y(field=fields[1], type="ordinal", sort=sort.get(fields[1])), color=alt.Color(**value),
                    )
                else:
                    group = "Gruppo" if len(fields) == 2 else fields[0]
                    chart = base.mark_bar().encode(
                        x=alt.X(**value), y=alt.Y(field=group, type="nominal", sort=[row[group] for row in rows],
                                                axis=alt.Axis(labelLimit=280)),
                    ).properties(height=max(180, 22 * len(rows)))
                axes = ["y"] if kind == "bar" else ["x", "y"]
                show_selectable_insight_chart(chart, plot.plot_id, rows, brush_axes=axes)
            show_insight_selection(view, plot, usage_path)
            if reuses_source:
                continue
            if pairs:
                with st.expander("Verifica le coppie più simili"):
                    st.dataframe(pairs, hide_index=True)
            with st.expander("Verifica i lotti"):
                st.dataframe([
                    {"CIG": lot.cig, "Pubblicazione": lot.published_on, "Numero di gara": lot.procedure_id,
                     "Centro di costo": lot.cost_center, "Oggetto del lotto": lot.title,
                     "Valore del lotto (€)": float(lot.lot_amount), "Codice CPV": lot.cpv_code}
                    for lot in evidence.lots
                ], hide_index=True)


def show_insight_assistant(
    available: tuple[ProcurementLot, ...], source: tuple[Path, int, int],
) -> tuple[tuple[ProcurementLot, ...], tuple[str, ...]]:
    st.subheader("Esplora gli acquisti ANAC")
    usage_path = Path(os.getenv("ANAC_USAGE_DB") or ROOT / ".anac-usage.sqlite3")
    if not available:
        st.info("L’export ANAC non contiene lotti da analizzare.")
        return (), ()
    all_years = sorted({lot.publication_year for lot in available})
    years = st.multiselect("Anni di pubblicazione", all_years, default=all_years, key="insight_years",
                           placeholder="Seleziona almeno un anno")
    lots = tuple(lot for lot in available if lot.publication_year in years)
    last_publication = max(lot.published_on for lot in available)
    st.caption(f"Fonte ANAC · Ultima pubblicazione nell’export: {last_publication}")
    filters = show_expense_treemap(lots, "lot_amount", prefix="insight", show_breakdown=False)
    labels = ("Anni di pubblicazione · " + ", ".join(map(str, years)),) if years else ("Nessun anno selezionato",)
    for dimension, value in filters:
        lots = tuple(lot for lot in lots if (cost_center_label(lot.cost_center) if dimension == "cost_center"
                                            else lot.category) == value)
        labels += (f"{ANAC_DIMENSIONS[dimension]} · {value}",)

    transcript: list[InsightExchange | str] = st.session_state.setdefault("insight_transcript", [])
    if previous_turn := st.session_state.pop("insight_chat", None):
        if not transcript:
            transcript.append(InsightExchange(*previous_turn, display_revision=0))
    displayed = st.session_state.get("insight_result")
    previous_scope = st.session_state.get("insight_scope_key")
    scope_key = (source, tuple(years), filters)
    if previous_scope != scope_key:
        st.session_state["insight_scope_key"] = scope_key
        st.session_state.pop("insight_result", None)
        reset_insight_selection()
        if transcript or displayed:
            change = "Fonte ANAC aggiornata" if previous_scope and previous_scope[0] != source else "Filtri aggiornati"
            transcript.append(" · ".join((change, *labels)))
        displayed = None

    plot_selection = st.session_state.get("insight_plot_selection")
    enabled = bool(os.getenv("OPENAI_API_KEY"))
    artifact = source[0].with_name(ARTIFACT_NAME)
    vectors = {}
    if artifact.is_file():
        try:
            vectors = cached_embeddings(file_version(artifact), source)
        except (OSError, ValueError, sqlite3.Error):
            logger.warning("ANAC embedding artifact unavailable", exc_info=True)
    if not vectors:
        st.caption("Confronto per similarità non disponibile per questo export.")
    actions = st.container(horizontal=True)
    analyze = actions.button("Analizza", type="primary", disabled=not (enabled and filters and lots), key="insight_analyze")
    actions.button("Ripristina vista", key="insight_reset", on_click=reset_insight_view, args=(all_years,))
    with anac_assistant_window():
        if not enabled:
            st.caption("Per attivare l’analisi assistita, configura OPENAI_API_KEY sul server.")
        has_exchanges = any(isinstance(entry, InsightExchange) for entry in transcript)
        conversation = st.container(key="insight_conversation", height=300 if has_exchanges else "content",
                                    border=False, autoscroll=True)
        for entry in transcript:
            if isinstance(entry, InsightExchange):
                conversation.chat_message("user").text(entry.question)
                conversation.chat_message("assistant").text(entry.reply)
            else:
                conversation.caption(entry)
        selection_position = st.container()
        with st.form("insight_question", clear_on_submit=True, border=False):
            prompt = st.text_input("Chiedi dei lotti", max_chars=1200, disabled=not (enabled and lots),
                                   placeholder="Quali centri pubblicano più spesso affidamenti diretti nel 2025?",
                                   key="insight_prompt")
            submit = st.form_submit_button("Invia domanda", type="primary", disabled=not (enabled and lots))
        usage_position = st.container()

    question = prompt.strip() if submit and not analyze else ""
    if analyze or question:
        if question:
            conversation.chat_message("user").text(question)
            feedback = conversation.chat_message("assistant")
        else:
            feedback = st.container()
        history = [entry for entry in transcript if isinstance(entry, InsightExchange)]
        display_revision = len(transcript) - len(history)
        display_change = next((entry for entry in reversed(transcript) if isinstance(entry, str)), None)
        usage = TurnUsage()
        started = datetime.now(UTC)
        completed = False
        try:
            with feedback, st.spinner("Analisi dei lotti ANAC…"), OpenAI(max_retries=0) as client:
                outcome = run_insights(
                    client, DEFAULT_REQUEST.read_text(encoding="utf-8").strip() if analyze else question,
                    available, lots, labels, vectors, usage, exploratory=analyze,
                    selected_center=any(dimension == "cost_center" for dimension, _ in filters),
                    displayed=displayed, history=history, display_revision=display_revision, display_change=display_change,
                    plot_selection=plot_selection,
                )
            if question:
                reply = outcome.message or "Analisi aggiornata."
                transcript.append(InsightExchange(question, reply, display_revision))
                feedback.text(reply)
            if isinstance(outcome, InsightReply) and outcome.updated_display:
                st.session_state["insight_result"] = outcome.updated_display
                change = "Rappresentazioni aggiunte accanto ai grafici di origine."
                transcript.append(change)
                conversation.caption(change)
            elif isinstance(outcome, InsightResult):
                st.session_state["insight_result"] = outcome
                reset_insight_selection()
                if outcome.findings or (displayed and displayed.findings):
                    change = "Grafici aggiornati." if outcome.findings else "Grafici precedenti rimossi."
                    transcript.append(change)
                    conversation.caption(change)
            completed = True
        except QueryError as error:
            feedback.warning(str(error))
        except (OpenAIError, ValidationError, OSError, ValueError):
            logger.warning("ANAC insight turn failed", exc_info=True)
            feedback.error("Analisi assistita non disponibile. Riprova tra poco.")
        finally:
            try:
                save_usage(usage_path, started, MODEL, completed, usage, view="Analisi ANAC")
            except sqlite3.Error:
                logger.exception("Could not save ANAC assistant usage")
                feedback.warning("Non è stato possibile registrare i consumi di questa richiesta.")
    elif submit:
        conversation.warning("Scrivi una domanda sui lotti da analizzare.")

    if result := st.session_state.get("insight_result"):
        if attached := st.session_state.get("insight_plot_selection"):
            selected_view = next((view for view in result.views() if view.plot_id == attached.plot_id), None)
            if selected_view:
                plot = selected_view.plot()
                labels_preview = [
                    " · ".join(map(str, plot.rows[index][:len(plot.dimensions)] or plot.rows[index]))
                    for index in attached.row_indices[:3]
                ]
                if len(attached.row_indices) > 3:
                    labels_preview.append(f"+{len(attached.row_indices) - 3}")
                with selection_position.container(border=True):
                    st.caption(f"Selezione · {selected_view.finding.title} · {', '.join(labels_preview)}")
                    st.button(
                        "Rimuovi selezione", key="insight_remove_plot_selection", on_click=st.session_state.pop,
                        args=("insight_plot_selection", None),
                    )
        show_insight_result(result, usage_path=usage_path if enabled else None)
    with usage_position:
        show_anac_usage(usage_path, view="Analisi ANAC")
    return lots, labels


def show_anac_insights() -> None:
    st.html(ROOT / "anac_dashboard.css")
    try:
        version = file_version(ANAC_FILE)
        available = tuple({lot.cig: lot for lot in cached_procurement(version)}.values())
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare i dati ANAC. {error}")
        return
    scoped_lots, labels = show_insight_assistant(available, version)
    st.subheader("Approfondimenti sugli acquisti")
    if labels:
        st.caption(" · ".join(labels))
    if not scoped_lots:
        st.info("Nessun lotto nel perimetro selezionato.")
        return

    coordination, procedures = st.columns(2, gap="large")
    with coordination:
        show_anac_coordination(scoped_lots)
    with procedures:
        show_anac_procedure_insight(scoped_lots)

    lots = {lot.cig: lot for lot in scoped_lots}
    with st.expander("Approfondimento: fornitori che vincono insieme"):
        try:
            awardee_version = file_version(AWARDEES_FILE)
            links, names = cached_awardees(awardee_version)
            pairs = cached_winning_pairs(
                awardee_version, {cig for cig, lot in lots.items() if lot.outcome == "AGGIUDICATA"},
            )
        except (OSError, ValueError, csv.Error) as error:
            st.warning(f"Impossibile caricare gli aggiudicatari ANAC. {error}")
        else:
            data = AnacData(list(lots.values()), [], links, names, pairs)
            show_supplier_teams(lots, names, rank_supplier_teams(data, lots), widget_key="insights_pair")

    with st.expander("Fonti e conteggi"):
        st.markdown(
            "Fonte: [ANAC · Dati aperti BDNCP](https://pubblicitalegale.anticorruzione.it/bdncp). "
            "I centri di costo sono le denominazioni riportate nell’export. "
            "Il valore dei lotti usa gli importi pubblicati. Il conteggio delle procedure usa numeri di gara distinti. "
            "Il confronto tra fornitori usa i ruoli riportati nell’export degli aggiudicatari."
        )


def show_pilot_detail(
    lot: PilotLot, available_cigs: set[str], offers: list[dict[str, str]], prices: list[dict[str, str]],
) -> None:
    row = lot.row
    if row["data_pubblicazione_anac"]:
        date_source = "Pubblicazione ANAC"
    elif row["data_pubblicazione_esito_comune"]:
        date_source = "Pubblicazione esito comunale"
    else:
        date_source = "Comunicazione SmartCIG"
    st.caption(f"Data della serie: {lot.series_date:%d/%m/%Y} · {date_source}")
    if amount := row["importo_aggiudicazione_eur"]:
        suffix = f" · {row['data_aggiudicazione']}" if row["data_aggiudicazione"] else ""
        st.caption(f"Importo di aggiudicazione riportato: {euro(Decimal(amount))}{suffix}")
    if framework := row["cig_accordo_quadro"]:
        suffix = "" if framework in available_cigs else " · Scheda non disponibile nella selezione"
        st.caption(f"CIG accordo quadro: {framework}{suffix}")
        if framework in available_cigs:
            st.button("Apri accordo quadro", on_click=st.session_state.update, kwargs={"pilot_detail": framework})
    if row["note"]:
        st.write(row["note"])
    for label, field in (
        ("Fonte CIG e accordo quadro", "fonte_cig_e_quadro"),
        ("Fonte aggiudicatario", "fonte_aggiudicatario"),
        ("Fonte importo e data di aggiudicazione", "fonte_importo_e_data_aggiudicazione"),
    ):
        if url := row[field]:
            st.link_button(label, url)
    if offer_rows := [offer for offer in offers if offer["cig"] == lot.cig]:
        st.subheader("Offerte")
        st.dataframe(
            [
                {
                    "Posizione riportata": int(rank) if (rank := offer["posizione_graduatoria_provvisoria"]) else None,
                    "Offerente": offer["offerente"],
                    "Importo offerto (€)": offer.get("importo_offerto_eur") or None,
                    "Ribasso dichiarato (%)": offer["ribasso_dichiarato_pct"],
                    "Esito": offer["esito_offerta"].replace("_", " "),
                    "Confrontabile nel pilota": offer["confrontabile_nel_demo"],
                    "Fonte": offer["fonte_url"],
                }
                for offer in offer_rows
            ],
            column_config={"Fonte": st.column_config.LinkColumn()},
            hide_index=True, width="stretch",
        )
    if price_rows := [price for price in prices if price["cig"] == lot.cig]:
        st.subheader("Prezzi unitari")
        st.dataframe(
            [
                {
                    "Voce": price["descrizione"],
                    "Fornitore": price["fornitore"],
                    "Unità": price["unita"],
                    "Quantità": price["quantita"] or None,
                    "Prezzo unitario (€)": price["prezzo_unitario_eur"],
                    "Totale riga (€)": price["totale_riga_eur"] or None,
                    "Tipo prezzo": price["tipo_prezzo"].replace("_", " "),
                    "IVA inclusa": price["iva_inclusa"],
                    "Fonte": price["fonte_url"],
                    "Riferimento": price.get("riferimento"),
                }
                for price in price_rows
            ],
            column_config={"Fonte": st.column_config.LinkColumn()},
            hide_index=True, width="stretch",
        )


def show_pilot_analytics(lots: list[PilotLot], names: dict[str, str]) -> None:
    by_family: dict[str, list[PilotLot]] = defaultdict(list)
    by_supplier: dict[str, list[PilotLot]] = defaultdict(list)
    for lot in sorted(lots, key=lambda lot: lot.series_date):
        by_family[lot.family].append(lot)
        if lot.provider is not None:
            by_supplier[lot.provider].append(lot)
    count, family_count, recurring, supplier_count = st.columns(4)
    count.metric("Acquisti nel pilota", italian_number(len(lots)))
    family_count.metric("Famiglie di acquisto", italian_number(len(by_family)))
    recurring.metric("Famiglie con più acquisti", italian_number(sum(len(rows) > 1 for rows in by_family.values())))
    supplier_count.metric("Fornitori collegati", italian_number(len(by_supplier)))

    st.subheader("Valore e ricorrenza per famiglia")
    family_rows = []
    for family, rows in by_family.items():
        amounts = [
            Decimal(amount) for lot in rows if (amount := lot.row["importo_aggiudicazione_eur"])
        ]
        latest = rows[-1]
        previous = rows[-2] if len(rows) >= 2 else None
        supplier_comparison = None
        if previous is not None:
            if latest.provider and previous.provider and not any(
                provider.startswith("pilota:") for provider in (latest.provider, previous.provider)
            ):
                supplier_comparison = (
                    "Stesso fornitore (ANAC)" if latest.provider == previous.provider else "Fornitori diversi (ANAC)"
                )
            elif latest.provider and previous.provider:
                latest_name = latest.row["aggiudicatario"].strip().casefold()
                previous_name = previous.row["aggiudicatario"].strip().casefold()
                supplier_comparison = (
                    "Stesso nome nelle fonti" if latest_name == previous_name else "Nomi diversi nelle fonti"
                )
            else:
                supplier_comparison = "Dati fornitore incompleti"
        family_rows.append({
            "Famiglia": family,
            "Importo aggiudicato rilevato (€)": sum(amounts) if amounts else None,
            "Acquisti": len(rows),
            "Con importo": len(amounts),
            "Ultima data della serie": latest.series_date,
            "Giorni tra gli ultimi due": (latest.series_date - previous.series_date).days if previous else None,
            "Ultimi due fornitori": supplier_comparison,
        })
    family_rows.sort(key=lambda row: (
        row["Importo aggiudicato rilevato (€)"] is None,
        -(row["Importo aggiudicato rilevato (€)"] or 0),
        row["Famiglia"],
    ))
    reported_totals = [
        row["Importo aggiudicato rilevato (€)"]
        for row in family_rows if row["Importo aggiudicato rilevato (€)"] is not None
    ]
    if len(reported_totals) > 1 and reported_totals[0] > reported_totals[1] and reported_totals[-1] >= 0:
        share = italian_number(reported_totals[0] * 100 / sum(reported_totals))
        st.markdown(
            f"**{family_rows[0]['Famiglia']}** rappresenta il **{share}%** "
            "del valore di aggiudicazione rilevato nella selezione."
        )
    st.caption(
        "Gli importi sommano le aggiudicazioni riportate per gli acquisti selezionati. "
        "Gli intervalli usano le date di pubblicazione o comunicazione e descrivono il campione pilota."
    )
    st.dataframe(
        family_rows,
        column_config={
            "Importo aggiudicato rilevato (€)": st.column_config.NumberColumn(format="localized"),
            "Con importo": st.column_config.NumberColumn(help="Acquisti con un importo di aggiudicazione riportato."),
            "Ultima data della serie": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Giorni tra gli ultimi due": st.column_config.NumberColumn(
                help="Giorni tra gli ultimi due acquisti della famiglia nella selezione.",
            ),
            "Ultimi due fornitori": st.column_config.TextColumn(
                help="Confronto per identità verificata in ANAC, oppure per nome riportato nelle fonti.",
            ),
        },
        hide_index=True, width="stretch",
    )

    if by_supplier:
        st.subheader("Acquisti per fornitore")
        st.dataframe(
            [
                {
                    "Fornitore": names[provider],
                    "Acquisti collegati": len(rows),
                    "Famiglie servite": ", ".join(sorted({lot.family for lot in rows})),
                    "Trimestri con acquisti": len({lot.quarter for lot in rows}),
                    "Ultima data della serie": rows[-1].series_date,
                    "Identità": "Nome dal pilota" if provider.startswith("pilota:") else "Corrispondenza ANAC",
                }
                for provider, rows in sorted(
                    by_supplier.items(), key=lambda item: (-len(item[1]), names[item[0]].casefold()),
                )
            ],
            column_config={"Ultima pubblicazione": st.column_config.DateColumn(format="DD/MM/YYYY")},
            hide_index=True, width="stretch",
        )
        if any(provider.startswith("pilota:") for provider in by_supplier):
            st.caption("Le identità basate sul solo nome sono conteggiate per CIG, in attesa di una corrispondenza verificata.")


def open_anac_heatmap_cell(categories: Sequence[str], cpv: str | None, awarded_only: bool) -> None:
    state = st.session_state
    selected = state["frequency_heatmap"]["selection"].get("heatmap_cell", [])
    if not selected:
        return
    cell = selected[0]
    state.update({
        "active_view": "Appalti ANAC",
        "anac_period": cell["periodo"],
        "anac_year": [],
        "anac_center": cell["centro"],
        "anac_category": list(categories),
        "anac_cpv": cpv,
        "anac_awarded": awarded_only,
        "anac_type": [],
        "anac_awardee": None,
        "frequency_category": list(categories),
        "frequency_cpv": cpv,
        "frequency_awarded": awarded_only,
    })


def show_cig_center_heatmap(
    lots: Sequence[ProcurementLot], labels: dict[tuple[int, int], str],
    categories: Sequence[str] = (), cpv: str | None = None, awarded_only: bool = False,
    *, embedded: bool = False,
) -> Sequence[ProcurementLot]:
    by_cell: dict[tuple[str, tuple[int, int]], list[ProcurementLot]] = defaultdict(list)
    for lot in lots:
        by_cell[lot.cost_center, publication_quarter(lot)].append(lot)
    centers = sorted(Counter(lot.cost_center for lot in lots).items(), key=lambda item: (-item[1], item[0]))
    records = []
    for center, _ in centers:
        for period, label in labels.items():
            cell_lots = by_cell.get((center, period), ())
            records.append({
                "centro": center,
                "centro_etichetta": cost_center_label(center),
                "periodo": period_key(period),
                "trimestre": label,
                "procedure": len({lot.procedure_id for lot in cell_lots if lot.procedure_id}),
                "lotti": len(cell_lots),
            })
    selection = alt.selection_point(
        name="heatmap_cell", fields=["centro", "periodo"], toggle=False, clear=False,
    )
    height = 185 + 26 * len(centers)
    chart = (
        alt.Chart(alt.Data(values=records), description="Procedure per centro di costo e trimestre")
        .mark_rect(cursor="pointer", cornerRadius=2)
        .encode(
            x=alt.X(
                "trimestre:O", sort=list(labels.values()), title=None,
                axis=alt.Axis(orient="top", labelAngle=-45),
            ),
            y=alt.Y(
                "centro_etichetta:N", sort=[cost_center_label(center) for center, _ in centers],
                title=None, axis=alt.Axis(labelLimit=185),
            ),
            color=alt.Color("procedure:Q", title="Procedure", scale=alt.Scale(scheme="teals"),
                            legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("centro_etichetta:N", title="Centro di costo"),
                alt.Tooltip("trimestre:O", title="Trimestre"),
                alt.Tooltip("procedure:Q", title="Procedure distinte"),
                alt.Tooltip("lotti:Q", title="Lotti"),
            ],
        )
        .add_params(selection)
        .properties(height=height)
    )
    st.markdown("#### Procedure per centro di costo e trimestre")
    st.caption(
        "Clicca una cella per evidenziare il centro di costo nella rete." if embedded
        else "Clicca una cella per aprire i lotti e gli aggiudicatari in Appalti ANAC."
    )

    def open_cell() -> None:
        open_anac_heatmap_cell(categories, cpv, awarded_only)

    with st.container(height=430 if len(centers) > 13 else "content", border=False):
        state = st.altair_chart(
            chart, width="stretch", height=height, key="analysis_heatmap" if embedded else "frequency_heatmap",
            on_select="rerun" if embedded else open_cell, selection_mode="heatmap_cell",
        )
    if embedded and (selected := state.selection.heatmap_cell):
        cell = selected[0]
        center = cell["centro"]
        period = next((period for period in labels if period_key(period) == cell["periodo"]), None)
        # A zero-count cell still identifies a centre.
        return by_cell.get((center, period)) or [lot for lot in lots if lot.cost_center == center]
    return ()


def show_cig_quarter_chart(
    by_quarter: dict[tuple[int, int], list[ProcurementLot]], labels: dict[tuple[int, int], str],
) -> None:
    periods = list(labels)
    records = []
    for period in periods:
        quarter_lots = by_quarter.get(period, ())
        counts = {
            "Procedure": len({lot.procedure_id for lot in quarter_lots if lot.procedure_id}),
            "Lotti": len(quarter_lots),
        }
        records.extend(
            {"trimestre": labels[period], "misura": measure, "conteggio": value}
            for measure, value in counts.items()
        )
    st.markdown("#### Procedure e lotti per trimestre")
    st.altair_chart(
        alt.Chart(alt.Data(values=records), description="Procedure distinte e lotti per trimestre di pubblicazione")
        .mark_bar().encode(
            x=alt.X("trimestre:O", sort=list(labels.values()), title=None),
            xOffset=alt.XOffset("misura:N", sort=["Procedure", "Lotti"]),
            y=alt.Y("conteggio:Q", title="Conteggio", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color(
                "misura:N", title=None, sort=["Procedure", "Lotti"], legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("trimestre:O", title="Trimestre"),
                alt.Tooltip("misura:N", title="Misura"),
                alt.Tooltip("conteggio:Q", title="Conteggio"),
            ],
        ).properties(height=290), width="stretch",
    )


def show_cig_frequency() -> None:
    try:
        modern = cached_procurement(file_version(ANAC_FILE))
        historical = cached_procurement(file_version(HISTORICAL_CIG_FILE))
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare lo storico ANAC. {error}")
        return
    all_lots = historical + modern
    if not all_lots:
        st.info("Gli export ANAC non contengono lotti.")
        return
    st.caption(
        "Procedure e lotti per data di pubblicazione. Lo storico comprende accordi quadro e contratti applicativi. "
        "Un lotto pubblicato può avere un esito ancora assente."
    )
    with st.sidebar:
        st.header("Filtri storico ANAC")
        years = st.multiselect(
            "Anno di pubblicazione", sorted({lot.publication_year for lot in all_lots}),
            placeholder="Tutti gli anni", key="frequency_year",
        )
        centers = st.multiselect(
            "Centro di costo", sorted({lot.cost_center for lot in all_lots}, key=str.casefold),
            format_func=cost_center_label, placeholder="Tutti i centri", key="frequency_center",
        )
        categories = st.multiselect(
            "Categoria CPV", sorted({lot.category for lot in all_lots}),
            placeholder="Tutte le categorie", key="frequency_category",
        )
        codes = {
            lot.cpv_code: lot.cpv for lot in all_lots
            if lot.cpv_code and (not categories or lot.category in categories)
            and (not years or lot.publication_year in years)
        }
        cpv = st.selectbox(
            "Codice CPV prevalente", sorted(codes, key=lambda code: (codes[code].casefold(), code)), index=None,
            format_func=lambda code: f"{codes[code]} · {code}", placeholder="Tutti i codici",
            key="frequency_cpv",
        )
        awarded_only = st.checkbox("Solo lotti segnati come aggiudicati", key="frequency_awarded")
    scoped = [
        lot for lot in all_lots
        if (not years or lot.publication_year in years)
        and (not centers or lot.cost_center in centers)
        and (not categories or lot.category in categories)
        and (cpv is None or lot.cpv_code == cpv)
        and (not awarded_only or lot.outcome == "AGGIUDICATA")
    ]
    if not scoped:
        st.info("Nessun lotto corrisponde ai filtri.")
        return

    by_quarter: dict[tuple[int, int], list[ProcurementLot]] = defaultdict(list)
    by_category: dict[str, list[ProcurementLot]] = defaultdict(list)
    for lot in scoped:
        by_quarter[publication_quarter(lot)].append(lot)
        by_category[lot.category].append(lot)
    procedures = {lot.procedure_id for lot in scoped if lot.procedure_id}
    periods = quarter_range(all_lots, years)
    last_lot = max(modern or historical, key=lambda lot: lot.published_on)
    cutoff = publication_quarter(last_lot)
    final_date = date.fromisoformat(last_lot.published_on)
    quarter_end = date(cutoff[0] + (cutoff[1] == 4), cutoff[1] % 4 * 3 + 1, 1)
    partial = (quarter_end - final_date).days > 1 and bool(modern)
    labels = {
        period: f"T{period[1]} {period[0]}" + ("*" if partial and period == cutoff else "")
        for period in periods
    }
    count, lot_count, active = st.columns(3)
    count.metric("Procedure distinte", italian_number(len(procedures)))
    lot_count.metric("Lotti", italian_number(len(scoped)))
    active.metric("Trimestri con lotti", f"{len(by_quarter)} / {len(periods)}")
    missing_procedure = sum(not lot.procedure_id for lot in scoped)
    if missing_procedure:
        st.caption(f"Lotti senza numero di gara: {italian_number(missing_procedure)}.")

    show_cig_quarter_chart(by_quarter, labels)
    if partial and cutoff in labels:
        st.caption(f"Il trimestre con asterisco è parziale. Ultima pubblicazione nell’export: {final_date:%d/%m/%Y}.")
    if any(year == 2023 for year, _ in periods):
        st.caption(
            "Il 2023 comprende i [CIG ordinari ANAC]"
            "(https://www.dati.gov.it/node/view-dataset/dataset?id=64a3fcfd-bf5f-484d-96cd-a19804ae5bf0). "
            "ANAC ha cambiato il sistema di rilevazione nel 2024."
        )

    show_cig_center_heatmap(scoped, labels, categories, cpv, awarded_only)
    st.markdown("#### Frequenza per categoria")
    st.dataframe(
        [
            {
                "Categoria CPV": category,
                "Procedure": len({lot.procedure_id for lot in lots if lot.procedure_id}),
                "Lotti": len(lots),
                "Trimestri con lotti": len({publication_quarter(lot) for lot in lots}),
                "Ultima pubblicazione": date.fromisoformat(max(lot.published_on for lot in lots)),
            }
            for category, lots in sorted(by_category.items(), key=lambda entry: (-len(entry[1]), entry[0]))
        ],
        column_config={"Ultima pubblicazione": st.column_config.DateColumn(format="DD/MM/YYYY")},
        hide_index=True, width="stretch",
    )
    with st.expander("Consulta i lotti per trimestre"):
        selected = st.selectbox(
            "Trimestre di pubblicazione", list(labels), index=len(labels) - 1, format_func=labels.get,
            key="frequency_quarter",
        )
        if quarter_lots := by_quarter.get(selected):
            st.dataframe(
                [
                    {"CIG": lot.cig, "Numero di gara": lot.procedure_id, "Oggetto del lotto": lot.title,
                     "CPV prevalente": lot.cpv_code, "Esito": lot.outcome or None}
                    for lot in sorted(quarter_lots, key=lambda lot: (lot.published_on, lot.cig), reverse=True)
                ],
                hide_index=True, width="stretch",
            )
        else:
            st.info("Nessun lotto per il trimestre e i filtri selezionati.")


@st.cache_data(max_entries=2)
def cached_smartcig(version: tuple[Path, int, int]) -> list[dict[str, str]]:
    path, _, _ = version
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        required = {"cig", "oggetto_lotto", "data_comunicazione", "oggetto_principale_contratto"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonne SmartCIG mancanti in {path.name}.")
        return list(reader)


def show_smartcig_frequency() -> None:
    st.caption(
        "[Archivio SmartCIG 2023](https://www.dati.gov.it/node/view-dataset/dataset?id=1db62cf5-7698-4d3d-903a-ed48d6d38e1d)"
        " · Trimestri per data di comunicazione. CPV ed esiti assenti nella fonte."
    )
    try:
        rows = cached_smartcig(file_version(SMARTCIG_FILE))
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare lo storico SmartCIG. {error}")
        return
    search = st.text_input("Cerca nell’oggetto del lotto", key="smartcig_search").strip().casefold()
    visible = [row for row in rows if search in row["oggetto_lotto"].casefold()]
    st.metric("Record SmartCIG", italian_number(len(visible)))
    if not visible:
        st.info("Nessun record corrisponde alla ricerca.")
        return
    counts = Counter((int(row["data_comunicazione"][5:7]) - 1) // 3 + 1 for row in visible)
    records = [{"trimestre": f"T{quarter} 2023", "record": counts[quarter]} for quarter in range(1, 5)]
    st.altair_chart(
        alt.Chart(alt.Data(values=records), description="Record SmartCIG per trimestre di comunicazione")
        .mark_bar().encode(
            x=alt.X("trimestre:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("record:Q", title="Record", axis=alt.Axis(tickMinStep=1)),
            tooltip=["trimestre:O", "record:Q"],
        ).properties(height=250), width="stretch",
    )
    st.dataframe(
        [
            {"CIG": row["cig"], "Oggetto del lotto": row["oggetto_lotto"],
             "Comunicazione": date.fromisoformat(row["data_comunicazione"]),
             "Tipo di contratto": row["oggetto_principale_contratto"]}
            for row in reversed(visible)
        ],
        column_config={"Comunicazione": st.column_config.DateColumn(format="DD/MM/YYYY")},
        hide_index=True, width="stretch",
    )


def show_supplier_overlap_chart(records: list[dict], widget_key: str) -> tuple[str, str] | None:
    periods = sorted({row["periodo"] for row in records})
    first_year, last_year = int(periods[0][:4]), int(periods[-1][:4])
    quarters = [
        display_period(key) for year in range(first_year, last_year + 1) for quarter in range(1, 5)
        if periods[0] <= (key := period_key((year, quarter))) <= periods[-1]
    ]
    ordered = sorted(records, key=lambda row: (-row["fornitori"], row["categoria"], row["periodo"]))
    categories = list(dict.fromkeys(row["categoria"] for row in ordered))
    selected_cell = alt.selection_point(name="overlap", fields=["periodo", "cpv"], toggle=False)
    height = 160 + 25 * len(categories)
    chart = (
        alt.Chart(alt.Data(values=records), description="Numero di fornitori per categoria CPV e trimestre")
        .mark_rect(cursor="pointer", cornerRadius=3)
        .encode(
            x=alt.X("trimestre:O", scale=alt.Scale(domain=quarters, paddingInner=0.1),
                    title=None, axis=alt.Axis(orient="top", labelAngle=-45)),
            y=alt.Y("categoria:N", sort=categories, title=None, axis=alt.Axis(labelLimit=215),
                    scale=alt.Scale(paddingInner=0.12)),
            color=alt.Color("fornitori:Q", title="Fornitori distinti", scale=alt.Scale(scheme="teals"),
                            legend=alt.Legend(orient="top", tickMinStep=1)),
            opacity=alt.condition(selected_cell, alt.value(1), alt.value(0.35)),
            tooltip=[
                alt.Tooltip("trimestre:O", title="Trimestre"),
                alt.Tooltip("categoria:N", title="Categoria CPV"),
                alt.Tooltip("fornitori:Q", title="Fornitori distinti"),
                alt.Tooltip("lotti:Q", title="Lotti distinti"),
                alt.Tooltip("casi:Q", title="Casi per centro di costo"),
                alt.Tooltip("evidenza:N", title="Corrispondenza migliore"),
            ],
        )
        .add_params(selected_cell)
        .properties(height=height)
    )
    st.markdown("#### Fornitori per categoria CPV e trimestre")
    st.caption("Le celle colorate indicano più fornitori. Una cella vuota indica che con questi filtri non emerge un caso. "
               "Seleziona una cella per filtrare i casi. Fai doppio clic per cancellare la selezione.")
    with st.container(height=455 if len(categories) > 11 else "content", border=False):
        state = st.altair_chart(
            chart, width="stretch", height=height, key=widget_key, on_select="rerun",
            selection_mode="overlap",
        )
    if selected := state.selection.overlap:
        return selected[0]["periodo"], selected[0]["cpv"]
    return None


def show_supply_comparisons(*, embedded: bool = False) -> Sequence[ProcurementLot] | None:
    st.caption(
        "Lotti di forniture e servizi aggiudicati nell’export ANAC 2024–2026. "
        "Il confronto usa CIG distinti, lo stesso CPV prevalente e aggiudicatari senza identità in comune. "
        "Per verificare prodotti o servizi identici servono le voci d’ordine o il capitolato."
    )
    try:
        lot_version = file_version(ANAC_FILE)
        awardee_version = file_version(AWARDEES_FILE)
        links, names = cached_awardees(awardee_version)
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare le forniture ANAC. {error}")
        return

    levels = ("Solo CPV in comune", "Titoli simili", "Stesso titolo")

    def center(lot: ProcurementLot) -> str:
        return lot.cost_center.strip() or "Centro non indicato"

    def quarter_label(period: tuple[int, int]) -> str:
        return f"T{period[1]} {period[0]}"

    with st.expander("Filtri confronto fornitori") if embedded else st.sidebar:
        if not embedded:
            st.header("Filtri confronto fornitori")
        contract_type = st.radio(
            "Tipo di contratto", ("FORNITURE", "SERVIZI"), format_func=str.capitalize, key="supply_match_type",
        )
        date_basis = st.radio(
            "Data usata per il trimestre", ("Pubblicazione", "Aggiudicazione"), key="supply_match_date",
            help="Il trimestre di aggiudicazione richiede una data di aggiudicazione presente nell’export.",
        )
        try:
            matches = cached_supplier_comparisons(lot_version, awardee_version, contract_type, date_basis == "Aggiudicazione")
        except (OSError, ValueError, csv.Error) as error:
            st.error(f"Impossibile caricare i lotti ANAC. {error}")
            return
        periods = sorted({period for period, _ in matches}, reverse=True)
        period_filter = st.selectbox(
            "Trimestre", periods, index=None, format_func=quarter_label,
            placeholder="Tutti i trimestri", key="supply_match_period",
        )
        cpv_labels = {}
        for (_, cpv), pairs in matches.items():
            cpv_labels.setdefault(cpv, pairs[0][1].cpv)
        cpv_filter = st.selectbox(
            "Codice CPV prevalente", sorted(cpv_labels, key=lambda cpv: (cpv_labels[cpv].casefold(), cpv)),
            index=None, format_func=lambda cpv: f"{cpv_labels[cpv]} · {cpv}",
            placeholder="Tutti i codici", key="supply_match_cpv",
        )
        centers = sorted({center(lot) for group in matches.values() for _, left, right in group for lot in (left, right)})
        center_filter = st.selectbox(
            "Centro di costo", centers, index=None, placeholder="Tutti i centri", key="supply_match_center",
        )
        level_filter = st.multiselect(
            "Corrispondenza", list(reversed(levels)), placeholder="Tutte le corrispondenze", key="supply_match_level",
            help="I titoli simili raggiungono una somiglianza testuale di almeno il 75% dopo la normalizzazione.",
        )
    if date_basis == "Aggiudicazione":
        st.caption("I lotti senza data di aggiudicazione sono esclusi da questo confronto.")

    cases = defaultdict(list)
    for (period, cpv), pairs in matches.items():
        if period_filter is not None and period != period_filter:
            continue
        if cpv_filter is not None and cpv != cpv_filter:
            continue
        for level, left, right in pairs:
            pair_centers = tuple(sorted({center(left), center(right)}))
            if center_filter is not None and center_filter not in pair_centers:
                continue
            if level_filter and levels[level] not in level_filter:
                continue
            cases[period, cpv, pair_centers].append((level, left, right))

    if not cases:
        st.info("Nessuna coppia di lotti corrisponde ai filtri.")
        return

    plot_groups = defaultdict(list)
    for (period, cpv, _), pairs in cases.items():
        plot_groups[period, cpv].append(pairs)
    plot_rows = []
    for (period, cpv), groups in plot_groups.items():
        comparisons = [pair for group in groups for pair in group]
        cigs = {lot.cig for _, left, right in comparisons for lot in (left, right)}
        strongest = max(comparisons, key=lambda pair: pair[0])
        plot_rows.append({
            "periodo": period_key(period),
            "trimestre": quarter_label(period),
            "cpv": cpv,
            "categoria": f"{cpv} · {cpv_labels[cpv]}",
            "fornitori": len({supplier for cig in cigs for supplier in links[cig]}),
            "lotti": len(cigs),
            "casi": len(groups),
            "evidenza": levels[strongest[0]],
        })
    filter_key = f"{contract_type}_{date_basis}_{period_filter}_{cpv_filter}_{center_filter}_{tuple(level_filter)}"
    focus = show_supplier_overlap_chart(plot_rows, f"supply_overlap_{filter_key}")
    if focus is not None:
        focused_cases = {
            case: pairs for case, pairs in cases.items() if (period_key(case[0]), case[1]) == focus
        }
        if focused_cases:
            cases = focused_cases
            st.caption(f"Selezione: {display_period(focus[0])} · CPV {focus[1]}.")

    ordered = sorted(cases, key=lambda case: (
        -max(level for level, _, _ in cases[case]), -case[0][0], -case[0][1], case[2], case[1],
    ))
    rows = []
    for period, cpv, pair_centers in ordered:
        pairs = cases[period, cpv, pair_centers]
        case_lots = {lot.cig for _, left, right in pairs for lot in (left, right)}
        suppliers = {supplier for cig in case_lots for supplier in links[cig]}
        strongest = max(pairs, key=lambda pair: pair[0])
        rows.append({
            "Trimestre": quarter_label(period),
            "Centro di costo": " / ".join(pair_centers),
            "CPV": cpv,
            "Descrizione CPV": strongest[1].cpv,
            "Corrispondenza migliore": levels[strongest[0]],
            "Lotti": len(case_lots),
            "Fornitori": len(suppliers),
            "Coppie di lotti": len(pairs),
        })
    st.markdown("#### Casi per centro di costo")
    st.caption(
        f"{italian_number(len(rows))} casi. Ogni riga raggruppa un trimestre, un CPV e uno o due centri di costo. "
        "Seleziona una riga per vedere i CIG e gli aggiudicatari."
    )
    selection = st.dataframe(
        rows, hide_index=True, width="stretch", height=315, on_select="rerun", selection_mode="single-row",
        column_config={
            "Centro di costo": st.column_config.TextColumn(width=275),
            "Descrizione CPV": st.column_config.TextColumn(width=180),
            "Corrispondenza migliore": st.column_config.TextColumn("Corrispondenza", width=140),
        },
        key=f"supply_matches_{filter_key}_{focus}",
    )
    selected_index = selection.selection.rows[0] if selection.selection.rows else 0
    if selected_index >= len(ordered):
        selected_index = 0
    selected = ordered[selected_index]
    st.markdown(f"#### Lotti del caso · {quarter_label(selected[0])} · CPV {selected[1]}")
    counterparts: dict[str, set[str]] = defaultdict(set)
    selected_lots = {}
    for _, left, right in cases[selected]:
        counterparts[left.cig].add(right.cig)
        counterparts[right.cig].add(left.cig)
        selected_lots.update({left.cig: left, right.cig: right})
    st.dataframe(
        [
            {
                "CIG": lot.cig,
                "Aggiudicatari": ", ".join(sorted(names[supplier] for supplier in links[lot.cig])),
                "Oggetto del lotto": lot.title,
                "Centro di costo": center(lot),
                "Pubblicazione": date.fromisoformat(lot.published_on),
                "Aggiudicazione": date.fromisoformat(lot.awarded_on) if lot.awarded_on else None,
                "Importo di aggiudicazione (€)": float(lot.award_amount) if lot.award_amount is not None else None,
                "CIG abbinati": ", ".join(sorted(counterparts[lot.cig])),
            }
            for lot in sorted(selected_lots.values(), key=lambda lot: (lot.published_on, lot.cig))
        ],
        column_config={
            "Pubblicazione": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Aggiudicazione": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Importo di aggiudicazione (€)": st.column_config.NumberColumn(format="%.2f"),
        },
        hide_index=True, width="stretch",
    )

    return list(selected_lots.values())


def show_purchase_frequency() -> None:
    st.subheader("Frequenza acquisti")
    view = st.radio(
        "Vista", ("Storico ANAC", "Confronto fornitori", "SmartCIG 2023", "Dettaglio pilota"),
        horizontal=True, key="frequency_view",
    )
    if view == "Storico ANAC":
        show_cig_frequency()
    elif view == "Confronto fornitori":
        show_supply_comparisons()
    elif view == "SmartCIG 2023":
        show_smartcig_frequency()
    else:
        show_purchase_pilot()


def show_purchase_pilot(*, embedded: bool = False) -> Sequence[PilotLot] | None:
    st.caption(
        "Campione pilota. Ogni acquisto conta una volta per CIG, inclusi i contratti applicativi. "
        "Gli accordi quadro sono riferimenti consultabili nel dettaglio."
    )
    try:
        versions = tuple(file_version(ROOT / "datasets" / name) for name in PILOT_FILES)
        lots, names, offers, prices = cached_pilot(versions, file_version(AWARDEES_FILE))
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Impossibile caricare il pilota acquisti. {error}")
        return
    purchases = [lot for lot in lots if lot.is_purchase]
    with st.expander("Filtri del pilota") if embedded else st.sidebar:
        if not embedded:
            st.header("Filtri frequenza acquisti")
        years = st.multiselect("Anno", sorted({lot.series_date.year for lot in purchases}), key="pilot_year")
        families = st.multiselect("Famiglia di acquisto", sorted({lot.family for lot in purchases}), key="pilot_family")
        suppliers = {lot.provider for lot in purchases if lot.provider is not None}
        supplier = st.selectbox(
            "Fornitore", sorted(suppliers, key=lambda key: names[key].casefold()), index=None,
            format_func=names.get, placeholder="Tutti i fornitori", key="pilot_supplier",
        )
    scope = [lot for lot in purchases if not years or lot.series_date.year in years]
    visible = [
        lot for lot in scope
        if (not families or lot.family in families) and (supplier is None or lot.provider == supplier)
    ]
    if visible:
        graph = purchase_network(visible, names, scope)
        show_pilot_analytics(visible, names)
        with st.expander("Rete di famiglie e fornitori"):
            st.caption("Clicca una bolla per vedere i CIG collegati. Il cursore del trimestre aggiorna la rete.")
            procurement_component()(data=graph, key="pilot_network")
    else:
        st.info("Nessun acquisto del pilota corrisponde ai filtri.")

    if embedded:
        return visible

    parent_cigs = {lot.row["cig_accordo_quadro"] for lot in visible}
    references = [
        lot for lot in lots if not lot.is_purchase and (
            lot.cig in parent_cigs or (
                supplier is None and (not years or lot.series_date.year in years)
                and (not families or lot.family in families)
            )
        )
    ]
    details = {lot.cig: lot for lot in [*visible, *references]}
    if not details:
        return
    offers_per_cig = Counter(row["cig"] for row in offers)
    prices_per_cig = Counter(row["cig"] for row in prices)
    st.subheader("Acquisti e accordi quadro")
    st.dataframe(
        [
            {
                "CIG": lot.cig,
                "Oggetto": lot.row["oggetto_sintetico"],
                "Famiglia": lot.family,
                "Data della serie": lot.series_date,
                "Tipo": lot.row["tipo_record"].replace("_", " "),
                "Fornitore": names.get(lot.provider),
                "Identità fornitore": (
                    "Nome dal pilota" if lot.provider.startswith("pilota:") else "Corrispondenza ANAC"
                ) if lot.provider else "Non disponibile",
                "CIG accordo quadro": lot.row["cig_accordo_quadro"] or None,
                "Nell’export CIG ordinari": lot.row["presente_dataset_base"] == "true",
                "Offerte nel pilota": offers_per_cig[lot.cig],
                "Prezzi unitari nel pilota": prices_per_cig[lot.cig],
            }
            for lot in sorted(details.values(), key=lambda lot: (-lot.series_date.toordinal(), lot.cig))
        ],
        column_config={"Data della serie": st.column_config.DateColumn(format="DD/MM/YYYY")},
        hide_index=True, width="stretch",
    )
    detail_options = list(details)
    available_details = offers_per_cig + prices_per_cig
    featured = max(detail_options, key=available_details.__getitem__)
    selected = st.selectbox(
        "Dettaglio per CIG", detail_options,
        index=detail_options.index(featured) if available_details[featured] else None, key="pilot_detail",
        format_func=lambda cig: f"{cig} · {details[cig].row['oggetto_sintetico']}",
    )
    if selected:
        show_pilot_detail(details[selected], set(details), offers, prices)


def main() -> None:
    st.set_page_config(page_title="Appalti del Comune di Genova", layout="wide")
    st.title("Appalti del Comune di Genova")

    procurement, insights, pilot = st.tabs(
        list(VIEW_INPUTS), default="Appalti ANAC", key="active_view", on_change="rerun",
    )
    active_view = st.session_state.active_view
    for view, keys in VIEW_INPUTS.items():
        if view == active_view:
            continue
        # Re-save hidden widgets before Streamlit's widget cleanup drops their values.
        for key in keys:
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]

    if procurement.open:
        with procurement, st.container(key="anac_dashboard"):
            show_procurement()
        return
    if insights.open:
        with insights:
            show_anac_insights()
        return
    if pilot.open:
        with pilot:
            show_purchase_frequency()


if __name__ == "__main__":
    main()
