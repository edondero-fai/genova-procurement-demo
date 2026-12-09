"""Tool contracts and local operations for the Appalti ANAC assistant."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import Field

from anac_queries import (
    Aggregate, AnacData, ChartKind, Query, QueryError, Scope, TIME, ToolInput, aggregate_anac, resolve_value,
)
from procurement_network import (
    AwardeeLinks, NetworkEntity, NetworkFocus, NetworkSelection, NetworkView, network_lots, selected_network_lots,
)

NETWORK = "rete"
NETWORK_DETAIL = "dettaglio-rete"
MAX_CHARTS = 6


class ApplyChart(ToolInput):
    chart_id: str | None
    query_id: str | None
    kind: ChartKind


class SetNetwork(ToolInput):
    measure: Literal["lot_amount", "award_amount"] | None


class FocusRequest(ToolInput):
    kind: NetworkEntity | None
    name: str | None
    mode: Literal["filter", "highlight"]


class UpdateNetwork(ToolInput):
    show_cost_centers: bool | None
    awardee_links: AwardeeLinks | None
    focus: FocusRequest | None
    clear_focus: bool


DetailQuarter = Annotated[str, Field(pattern=r"^[0-9]{4}-T[1-4]$")]


class DetailSeries(ToolInput):
    metric: Literal["lot_count", "lot_amount"]
    kind: Literal["bar", "line"]


class UpdateNetworkDetail(ToolInput):
    series: list[DetailSeries] = Field(max_length=2)
    from_quarter: DetailQuarter | None
    through_quarter: DetailQuarter | None

    def includes(self, period: tuple[int, int]) -> bool:
        key = f"{period[0]}-T{period[1]}"
        return (self.from_quarter is None or self.from_quarter <= key) and (
            self.through_quarter is None or key <= self.through_quarter
        )


TOOL_MODELS = {
    "query_anac": Query,
    "apply_chart": ApplyChart,
    "set_network": SetNetwork,
    "update_network": UpdateNetwork,
    "update_network_detail": UpdateNetworkDetail,
}
TOOL_DESCRIPTIONS = {
    "query_anac": "Run an aggregate locally. Returns only a query ID and result shape.",
    "apply_chart": "Add a chart (null chart_id) or update an existing chart or rete. Null query_id reuses its query.",
    "set_network": "Restore rete. Null measure uses the sidebar measure, otherwise override the network measure.",
    "update_network": "Edit network bubbles and link visibility, or filter/highlight a cost centre, CPV category, or awardee. Null fields keep the current setting. Null focus kind and name reuse the current target.",
    "update_network_detail": "Edit the quarterly plot for the clicked network node. Set one or both metrics and a line or bar per metric. Null quarter bounds use the sidebar scope. Empty series restores the default plot.",
}
TOOLS = [
    {"type": "function", "name": name, "description": TOOL_DESCRIPTIONS[name],
     "parameters": model.model_json_schema(), "strict": True}
    for name, model in TOOL_MODELS.items()
]


@dataclass(frozen=True)
class ChartSpec:
    kind: ChartKind
    query: Query


@dataclass
class Layout:
    charts: dict[str, ChartSpec] = field(default_factory=dict)
    network_measure: Literal["lot_amount", "award_amount"] | None = None
    last_edited: str | None = None
    network_view: NetworkView = NetworkView()
    network_detail: UpdateNetworkDetail | None = None

    def context(self, selection: NetworkSelection | None = None) -> dict:
        return {
            "last_edited": self.last_edited,
            "charts": [
                {"id": chart_id, "kind": spec.kind, "query": spec.query.model_dump()}
                for chart_id, spec in self.charts.items()
            ],
            "network_slot": NETWORK,
            "network_measure_override": self.network_measure,
            "network_cost_centers": self.network_view.show_cost_centers,
            "network_awardee_links": self.network_view.awardee_links,
            "network_detail_selection": selection.kind if selection else None,
            "network_detail": self.network_detail.model_dump() if self.network_detail else None,
            "network_focus": (
                {"kind": self.network_view.focus.kind, "mode": self.network_view.focus.mode}
                if self.network_view.focus else None
            ),
        }


def update_network_view(request: UpdateNetwork, current: NetworkView, data: AnacData, scope: Scope) -> NetworkView:
    show_centers = current.show_cost_centers if request.show_cost_centers is None else request.show_cost_centers
    focus = None if request.clear_focus else current.focus
    if target := request.focus:
        if request.clear_focus:
            raise QueryError("Scegli se impostare o rimuovere il focus.")
        if target.kind is None and target.name is None and focus:
            focus = NetworkFocus(focus.kind, focus.key, target.mode)
        elif target.kind is not None and target.name is not None:
            scope_lots = data.select(data.year_scope(scope), scope)
            if target.kind == "awardee":
                labels = {
                    provider: data.names[provider] for lot in scope_lots for provider in data.links.get(lot.cig, ())
                    if not scope.get("awardee") or provider in scope["awardee"]
                }
            else:
                labels = {value: value for lot in scope_lots if (value := getattr(lot, target.kind)).strip()}
            focus = NetworkFocus(target.kind, resolve_value(target.name, labels, target.kind), target.mode)
        else:
            raise QueryError("Indica il nome di un centro di costo, una categoria CPV o un aggiudicatario nella rete.")
        if focus.kind == "cost_center":
            if request.show_cost_centers is False:
                raise QueryError("Per mettere a fuoco un centro di costo servono le bolle dei centri.")
            show_centers = True
    elif not show_centers and focus and focus.kind == "cost_center":
        focus = None
    return NetworkView(show_centers, focus, request.awardee_links or current.awardee_links)


def chart_shape(query: Query, kind: ChartKind, cardinalities: list[int]) -> None:
    dimensions = len(query.group_by)
    time_axes = TIME.intersection(query.group_by)
    if kind == "metric" and dimensions:
        raise QueryError("Per mostrare un totale rimuovi il raggruppamento.")
    if kind == "bar" and not dimensions:
        raise QueryError("Per un grafico a barre serve almeno un raggruppamento.")
    if kind == "line" and len(time_axes) != 1:
        raise QueryError("Per un grafico a linee serve un asse temporale.")
    if kind == "heatmap" and dimensions != 2:
        raise QueryError("Per una mappa di calore servono due raggruppamenti.")
    if kind in {"line", "bar"} and dimensions == 2:
        series_index = 1 if kind == "bar" else int(query.group_by[0] in TIME)
        if cardinalities[series_index] > 12:
            raise QueryError("Ci sono troppe serie per il grafico. Restringi i filtri o usa una tabella.")
    if kind == "bar" and cardinalities[0] > 30:
        raise QueryError("Ci sono troppe categorie per il grafico. Chiedi una classifica o usa una tabella.")


def execute_tool(
    name: str, raw_arguments: str, call_index: int, data: AnacData, scope: Scope,
    staged: Layout, queries: dict[str, tuple[Query, Aggregate]],
    selection: NetworkSelection | None = None, periods: Sequence[tuple[int, int]] = (),
) -> dict:
    arguments = TOOL_MODELS[name].model_validate_json(raw_arguments)
    if isinstance(arguments, Query):
        result = aggregate_anac(data, scope, arguments)
        result.require_values(arguments)
        query_id = f"q{call_index}"
        queries[query_id] = arguments, result
        tool_result = {
            "status": "ok", "query_id": query_id, "rows": len(result.rows),
            "cardinalities": result.cardinalities(arguments),
            "truncated": result.truncated,
        }
    elif isinstance(arguments, ApplyChart):
        chart_id = arguments.chart_id
        if chart_id is None:
            if sum(key != NETWORK for key in staged.charts) >= MAX_CHARTS:
                raise QueryError("Ci sono già sei grafici aggiunti. Aggiorna un grafico esistente.")
            chart_id = next(f"grafico-{i}" for i in range(1, MAX_CHARTS + 1) if f"grafico-{i}" not in staged.charts)
        elif chart_id != NETWORK and chart_id not in staged.charts:
            raise QueryError("Il grafico da aggiornare non è presente.")
        existing = staged.charts.get(chart_id)
        if arguments.query_id in queries:
            query, result = queries[arguments.query_id]
        elif arguments.query_id is None and existing:
            query = existing.query
            result = aggregate_anac(data, scope, query)
        else:
            raise QueryError("Seleziona un risultato della richiesta corrente o una vista con una query.")
        result.require_values(query)
        chart_shape(query, arguments.kind, result.cardinalities(query))
        staged.charts[chart_id] = ChartSpec(arguments.kind, query)
        staged.last_edited = chart_id
        tool_result = {"status": "ok", "chart_id": chart_id}
    elif isinstance(arguments, UpdateNetwork):
        staged.network_view = update_network_view(arguments, staged.network_view, data, scope)
        staged.charts.pop(NETWORK, None)
        staged.last_edited = NETWORK
        tool_result = {"status": "ok", "chart_id": NETWORK}
    elif isinstance(arguments, UpdateNetworkDetail):
        if NETWORK in staged.charts:
            raise QueryError("Ripristina la rete ANAC e seleziona una bolla per modificare il dettaglio.")
        if arguments.series:
            if selection is None:
                raise QueryError("Seleziona una bolla della rete ANAC per modificare il dettaglio.")
            awardee = next(iter(scope.get("awardee", ())), None)
            lots, awardee = network_lots(
                data.select(data.year_scope(scope), scope), data.links, awardee, staged.network_view,
            )
            if not selected_network_lots(lots, data.links, awardee, staged.network_view, selection):
                raise QueryError("La bolla selezionata non è visibile con i filtri attuali.")
            if len({series.metric for series in arguments.series}) != len(arguments.series):
                raise QueryError("Scegli una sola visualizzazione per ciascuna misura del dettaglio.")
            if not any(map(arguments.includes, periods)):
                raise QueryError("Scegli un intervallo di trimestri incluso nei filtri attuali.")
        staged.network_detail = arguments if arguments.series else None
        staged.last_edited = NETWORK_DETAIL
        tool_result = {"status": "ok", "chart_id": NETWORK_DETAIL}
    else:
        staged.charts.pop(NETWORK, None)
        staged.network_measure = arguments.measure
        staged.last_edited = NETWORK
        tool_result = {"status": "ok", "chart_id": NETWORK}
    return tool_result
