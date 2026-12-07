"""Local, validated aggregates for Appalti ANAC."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal
from unicodedata import combining, normalize

from pydantic import BaseModel, ConfigDict, Field

from procurement import ProcurementLot
from procurement_network import publication_quarter

Dimension = Literal[
    "year", "quarter", "category", "cpv", "contract_type", "procedure",
    "cost_center", "outcome", "awardee",
]
Metric = Literal["lot_count", "procedure_count", "awardee_count", "lot_amount", "award_amount"]
ChartKind = Literal["bar", "line", "heatmap", "table", "metric"]
Scope = dict[Dimension, tuple[str, ...]]
TIME = {"year", "quarter"}
MONEY = {"lot_amount", "award_amount"}
MAX_ROWS = 120

DIMENSION_LABELS = {
    "year": "Anno di pubblicazione",
    "quarter": "Trimestre di pubblicazione",
    "category": "Categoria CPV",
    "cpv": "Codice CPV prevalente",
    "contract_type": "Tipo di contratto",
    "procedure": "Tipo di procedura",
    "cost_center": "Centro di costo",
    "outcome": "Esito",
    "awardee": "Aggiudicatario collegato",
}
METRIC_LABELS = {
    "lot_count": "Lotti distinti",
    "procedure_count": "Procedure distinte con numero di gara",
    "awardee_count": "Aggiudicatari distinti collegati",
    "lot_amount": "Valore dei lotti",
    "award_amount": "Importi di aggiudicazione disponibili",
}


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FilterOverride(ToolInput):
    dimension: Dimension
    values: list[str] = Field(max_length=12)


class Query(ToolInput):
    metric: Metric
    group_by: list[Dimension] = Field(max_length=2)
    filters: list[FilterOverride] = Field(max_length=len(DIMENSION_LABELS))
    top_n: int | None = Field(ge=1, le=30)


class QueryError(ValueError):
    """A controlled message suitable for an ANAC tool result and for the UI."""


@dataclass(frozen=True)
class AnacData:
    modern: Sequence[ProcurementLot]
    historical: Sequence[ProcurementLot]
    links: dict[str, set[str]]
    names: dict[str, str]

    def year_scope(self, scope: Scope) -> Sequence[ProcurementLot]:
        if not TIME.intersection(scope):
            return self.modern or self.historical
        years = scope.get("year", ())
        if not years:
            years = tuple(quarter[:4] for quarter in scope.get("quarter", ()))
        lots = [*self.historical, *self.modern]
        return [lot for lot in lots if str(lot.publication_year) in years] if years else lots

    def select(self, lots: Sequence[ProcurementLot], scope: Scope) -> list[ProcurementLot]:
        filters = [(dimension, set(values)) for dimension, values in scope.items() if values and dimension != "year"]
        return [
            lot for lot in lots
            if all(
                bool(values.intersection(self.links.get(lot.cig, ()))) if dimension == "awardee"
                else dimension_value(lot, dimension) in values
                for dimension, values in filters
            )
        ]


def dimension_value(lot: ProcurementLot, dimension: Dimension) -> str:
    if dimension == "year":
        return str(lot.publication_year)
    if dimension == "quarter":
        year, quarter = publication_quarter(lot)
        return f"{year}-T{quarter}"
    if dimension == "cpv":
        return lot.cpv_code
    return getattr(lot, dimension)


def normalized_label(value: str) -> str:
    decomposed = normalize("NFKD", value.casefold())
    return " ".join("".join(char for char in decomposed if not combining(char)).split())


def resolve_value(value: str, labels: dict[str, str], dimension: Dimension) -> str:
    term = normalized_label(value)
    if not term or len(value) > 160:
        raise QueryError("Usa un valore di filtro breve e specifico.")
    exact_keys = [key for key in labels if normalized_label(key) == term]
    if len(exact_keys) == 1:
        return exact_keys[0]
    exact_labels = [key for key, label in labels.items() if normalized_label(label) == term]
    matches = exact_labels or [
        key for key, label in labels.items()
        if len(term) >= 3 and (term in normalized_label(key) or term in normalized_label(label))
    ]
    if len(matches) == 1:
        return matches[0]
    reason = "ambiguo" if matches else "non trovato"
    raise QueryError(f"Filtro {reason} per {DIMENSION_LABELS[dimension].lower()}. Specifica un valore più preciso.")


def query_scope(data: AnacData, inherited: Scope, overrides: list[FilterOverride]) -> Scope:
    dimensions = {item.dimension for item in overrides}
    if len(dimensions) != len(overrides):
        raise QueryError("Usa un solo filtro per dimensione.")
    scope = inherited.copy()
    if dimensions.intersection(TIME):
        scope.pop("year", None)
        scope.pop("quarter", None)
    for item in overrides:
        dimension = item.dimension
        if dimension == "awardee":
            labels = data.names
        else:
            labels = {
                key: (lot.cpv if dimension == "cpv" else key)
                for rows in (data.historical, data.modern) for lot in rows
                if (key := dimension_value(lot, dimension))
            }
        scope[dimension] = tuple(dict.fromkeys(resolve_value(value, labels, dimension) for value in item.values))
    return scope


@dataclass(frozen=True)
class Aggregate:
    rows: list[tuple[tuple[str, ...], Decimal | int | None]]
    truncated: bool
    missing: int
    linked: int
    lot_count: int
    historical: bool
    overrides: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def has_values(self) -> bool:
        return any(value is not None for _, value in self.rows)

    def cardinalities(self, query: Query) -> list[int]:
        return [len({keys[index] for keys, _ in self.rows}) for index in range(len(query.group_by))]

    def require_values(self, query: Query) -> None:
        if self.has_values:
            return
        if self.historical and (query.metric in {"award_amount", "awardee_count"} or "awardee" in query.group_by):
            raise QueryError("L’archivio 2023 non include importi di aggiudicazione e dettagli degli aggiudicatari.")
        raise QueryError("Non ci sono valori disponibili per questa combinazione di misura e filtri.")


def trend_rows(result: Aggregate, query: Query) -> list[tuple[tuple[str, ...], Decimal | int | None]]:
    """Include gaps so the line chart preserves time spacing and breaks at missing values."""
    time_axis = next(index for index, dimension in enumerate(query.group_by) if dimension in TIME)
    periods = [keys[time_axis] for keys, _ in result.rows]
    first, last = min(periods), max(periods)
    year_range = range(int(first[:4]), int(last[:4]) + 1)
    if query.group_by[time_axis] == "year":
        timeline = [str(year) for year in year_range]
    else:
        timeline = [f"{year}-T{quarter}" for year in year_range for quarter in range(1, 5)
                    if first <= f"{year}-T{quarter}" <= last]
    series = sorted({keys[:time_axis] + keys[time_axis + 1:] for keys, _ in result.rows})
    values = dict(result.rows)
    keys = [group[:time_axis] + (period,) + group[time_axis:] for period in timeline for group in series]
    return [(key, values.get(key)) for key in keys]


def aggregate_anac(data: AnacData, inherited: Scope, query: Query) -> Aggregate:
    if len(set(query.group_by)) != len(query.group_by):
        raise QueryError("Scegli dimensioni di raggruppamento diverse.")
    if query.top_n is not None and (len(query.group_by) != 1 or TIME.intersection(query.group_by)):
        raise QueryError("La classifica richiede una sola dimensione non temporale.")
    if query.metric in MONEY and "awardee" in query.group_by:
        raise QueryError("Gli importi ANAC sono disponibili per lotto. Per confrontare gli aggiudicatari usa il numero di lotti.")

    scope = query_scope(data, inherited, query.filters)
    lots = {lot.cig: lot for lot in data.select(data.year_scope(scope), scope)}
    grouped: dict[tuple[str, ...], list[ProcurementLot]] = defaultdict(list)
    awards = {cig: data.links.get(cig, set()) for cig in lots}
    if scope.get("awardee"):
        selected = set(scope["awardee"])
        awards = {cig: providers & selected for cig, providers in awards.items()}
    award_group = "awardee" in query.group_by
    for lot in lots.values():
        for provider in awards[lot.cig] if award_group else ("",):
            keys = tuple(provider if dimension == "awardee" else dimension_value(lot, dimension) for dimension in query.group_by)
            grouped[keys].append(lot)

    award_index = query.group_by.index("awardee") if award_group else None
    rows = []
    for keys, group in grouped.items():
        if query.metric == "lot_count":
            value = len(group)
        elif query.metric == "procedure_count":
            value = len({lot.procedure_id for lot in group if lot.procedure_id})
        elif query.metric == "awardee_count":
            value = 1 if award_group else len({provider for lot in group for provider in awards[lot.cig]})
            if not value and all(lot.publication_year == 2023 for lot in group):
                value = None
        else:
            amounts = [amount for lot in group if (amount := getattr(lot, query.metric)) is not None]
            value = sum(amounts, Decimal(0)) if amounts else None
        if award_index is not None:
            keys = tuple(data.names[key] if index == award_index else key for index, key in enumerate(keys))
        rows.append((keys, value))
    if len(rows) > MAX_ROWS and query.top_n is None:
        raise QueryError("Il risultato è troppo ampio. Restringi i filtri o chiedi una classifica.")
    rows.sort(key=lambda row: row[0])
    truncated = query.top_n is not None and len(rows) > query.top_n
    if query.top_n is not None:
        rows = sorted(
            (row for row in rows if row[1] is not None), key=lambda row: row[1], reverse=True,
        )[:query.top_n]

    missing = (
        sum(lot.award_amount is None for lot in lots.values()) if query.metric == "award_amount"
        else sum(not lot.procedure_id for lot in lots.values()) if query.metric == "procedure_count" else 0
    )
    labels = tuple(
        (DIMENSION_LABELS[item.dimension], tuple(
            data.names[key] if item.dimension == "awardee" else key for key in scope[item.dimension]
        ))
        for item in query.filters
    )
    return Aggregate(
        rows, truncated, missing, sum(bool(providers) for providers in awards.values()), len(lots),
        any(lot.publication_year == 2023 for lot in lots.values()), labels,
    )
