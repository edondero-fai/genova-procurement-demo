"""Tool contracts and local operations for the Appalti ANAC assistant."""

from dataclasses import dataclass, field
from typing import Literal

from anac_queries import Aggregate, AnacData, ChartKind, Query, QueryError, Scope, TIME, ToolInput, aggregate_anac

NETWORK = "rete"
MAX_CHARTS = 6


class ApplyChart(ToolInput):
    chart_id: str | None
    query_id: str | None
    kind: ChartKind


class SetNetwork(ToolInput):
    measure: Literal["lot_amount", "award_amount"] | None


TOOL_MODELS = {
    "query_anac": Query,
    "apply_chart": ApplyChart,
    "set_network": SetNetwork,
}
TOOL_DESCRIPTIONS = {
    "query_anac": "Run an aggregate locally. Returns only a query ID and result shape.",
    "apply_chart": "Add a chart (null chart_id) or update an existing chart or rete. Null query_id reuses its query.",
    "set_network": "Restore rete. Null measure uses the sidebar measure, otherwise override the network measure.",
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

    def context(self) -> dict:
        return {
            "last_edited": self.last_edited,
            "charts": [
                {"id": chart_id, "kind": spec.kind, "query": spec.query.model_dump()}
                for chart_id, spec in self.charts.items()
            ],
            "network_slot": NETWORK,
            "network_measure_override": self.network_measure,
        }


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
    else:
        staged.charts.pop(NETWORK, None)
        staged.network_measure = arguments.measure
        staged.last_edited = NETWORK
        tool_result = {"status": "ok", "chart_id": NETWORK}
    return tool_result
