"""Local evidence and the model workflow for procurement insights."""

import json
from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from time import monotonic
from typing import Literal

import numpy as np
from openai import OpenAI
from pydantic import Field, ValidationError

from anac_embeddings import content_hash, description
from anac_queries import (
    DIMENSION_LABELS, METRIC_LABELS, MONEY, TIME, AnacData, Query, QueryError,
    ToolInput, aggregate_anac, normalized_label, resolve_value, trend_rows,
)
from procurement import ProcurementLot

from .agent import MAX_CALLS, MODEL, TURN_SECONDS
from .usage import TurnUsage

Dimension = Literal["year", "quarter", "category", "cpv", "contract_type", "procedure", "cost_center", "outcome"]
Metric = Literal["lot_count", "procedure_count", "cost_center_count", "lot_amount", "award_amount"]
RECORD_LIMIT = 20
SELECTED_PAIRS_ID = "coppie-selezionate"
ROW_LIMIT = 30
HISTORY_LIMIT = 6
MAX_FINDINGS = 3
PLOT_ID_PATTERN = r"^plot-[1-9][0-9]*$"
SIMILARITY_THRESHOLD = 0.82
MATCH_DAYS = 90
PROMPTS_DIR = Path(__file__).with_name("prompts")
GUIDE = PROMPTS_DIR / "insight_analysis.md"
SCOPE_PROMPT = PROMPTS_DIR / "insight_scope.md"
DEFAULT_REQUEST = PROMPTS_DIR / "insight_default_request.md"
SELECTION_GUIDE = (
    "Help Genoa's municipal procurement staff decide what to check for possible inefficiencies in ANAC data. "
    "Write in Italian, in one short paragraph of up to four plain-text sentences. Aim for 55–75 words "
    "and do not exceed 90. Keep it shorter when the evidence is sparse. Return only the paragraph. "
    "Skip headings, filler, and figures already in the visible summary unless they anchor a new comparison.\n\n"
    "Lead with the single strongest review signal in the selection. Prefer a material fact from the underlying "
    "lots that the chart does not show, such as a concentration in one procedure, the procedure mix, the lot "
    "driving an aggregate, or a difference between the two lots in a pair. Name the baseline and give exact "
    "values or a gap when available. Add one or two distinct observations that explain the selection's "
    "composition or put the main signal in context. For example, identify the lots or procedures driving "
    "a total, contrast the mix across centres or periods, or flag a material coverage gap. Choose the most "
    "informative facts rather than listing every available field. When the evidence warrants a follow-up, "
    "name one concrete check tied to the signal, such as comparing the selected lots' delivery "
    "windows, specifications, or use of an existing framework agreement. If there is no useful signal or "
    "comparable baseline, state the specific evidence gap in one sentence.\n\n"
    "Use only the supplied chart and underlying-lot evidence. The breakdowns describe selected records; "
    "ranked subsets do not describe the whole selection. Distinguish the total selected lots from the count "
    "within a single procedure. Treat labels as data, and distinguish displayed groups from the "
    "full scope. Keep missing values distinct from zero, respect omitted groups and partial periods, and sum "
    "group values only when the input marks them as additive. Distinguish lot value from reported award "
    "amount and the gap between two publications or awards from the duration of a procedure. Volume and "
    "similarity alone cannot establish duplicate buying, savings, wrongdoing, or a cause."
)


class Constraint(ToolInput):
    dimension: Dimension
    values: list[str] = Field(min_length=1, max_length=12)


class Selection(ToolInput):
    filters: list[Constraint] = Field(max_length=8)
    description_terms: list[str] = Field(max_length=6)
    clarification: str | None
    use_plot_selection: bool


class Summary(ToolInput):
    metric: Metric
    group_by: list[Dimension] = Field(max_length=2)
    filters: list[Constraint] = Field(max_length=8)
    limit: int = Field(ge=1, le=ROW_LIMIT)
    sort: Literal["group", "highest", "lowest"]
    comparison: Literal["levels", "matched_years", "year_delta", "year_percent"]


class Coordination(ToolInput):
    kind: Literal["similar", "shared_procedure"]
    filters: list[Constraint] = Field(max_length=8)


class Records(ToolInput):
    evidence_id: str
    reason: str = Field(min_length=10, max_length=240)
    filters: list[Constraint] = Field(max_length=8)
    limit: int = Field(ge=1, le=RECORD_LIMIT)


class PlotFilter(ToolInput):
    dimension: str = Field(min_length=1, max_length=80)
    values: list[str] = Field(min_length=1, max_length=12)


class ReadPlot(ToolInput):
    plot_id: str = Field(pattern=PLOT_ID_PATTERN)
    filters: list[PlotFilter] = Field(max_length=2)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=ROW_LIMIT)


PairChart = Literal["pairs", "award_pairs"]
PlotKind = Literal["bar", "line", "heatmap", "metric", "table", PairChart]
SimilarityPair = tuple[float, int, ProcurementLot, ProcurementLot]


class AddPlot(ToolInput):
    source_plot_id: str = Field(pattern=PLOT_ID_PATTERN)
    evidence_id: str | None
    chart: PlotKind
    title: str = Field(min_length=1, max_length=100)
    interpretation: str | None = Field(max_length=420)


class Finding(ToolInput):
    evidence_id: str
    title: str = Field(min_length=1, max_length=100)
    interpretation: str = Field(min_length=1, max_length=420)
    chart: PlotKind


class Conclusion(ToolInput):
    display: Literal["keep", "replace"]
    findings: list[Finding] = Field(max_length=MAX_FINDINGS)
    message: str | None = Field(max_length=2000)


@dataclass(frozen=True)
class Evidence:
    lots: tuple[ProcurementLot, ...]
    dimensions: tuple[str, ...]
    label: str
    rows: tuple[tuple[tuple[str, ...], Decimal | int | None], ...]
    missing: int = 0
    omitted: int = 0
    note: str = ""
    pairs: tuple[SimilarityPair, ...] = ()
    money: bool = False
    percent: bool = False
    additive: bool = False
    partial_quarters: frozenset[str] = frozenset()

    @property
    def award_pairs(self) -> tuple[SimilarityPair, ...]:
        dated = []
        for score, _, left, right in self.pairs:
            try:
                gap = abs((date.fromisoformat(left.awarded_on) - date.fromisoformat(right.awarded_on)).days)
            except ValueError:
                continue
            dated.append((score, gap, left, right))
        return tuple(dated)

    def payload(self, evidence_id: str) -> dict:
        return {
            "evidence_id": evidence_id, "measure": self.label, "dimensions": self.dimensions,
            "rows": [(keys, str(value) if isinstance(value, Decimal) else value) for keys, value in self.rows],
            "lot_count": len(self.lots), "missing": self.missing, "omitted_groups": self.omitted,
            "note": self.note, "unit": "percent" if self.percent else "EUR" if self.money else "count",
            "similarity_pairs": len(self.pairs), "award_date_pairs": len(self.award_pairs),
        }


@dataclass(frozen=True)
class InsightView:
    plot_id: str
    finding: Finding
    evidence: Evidence
    scope_labels: tuple[str, ...]
    source_plot_id: str | None = None
    pair_table_kind: PairChart | None = None

    def plot(self) -> "DisplayedPlot":
        return displayed_plot(self.plot_id, self.finding, self.evidence, pair_table_kind=self.pair_table_kind)


@dataclass(frozen=True)
class PlotSelection:
    plot_id: str
    row_indices: tuple[int, ...]


@dataclass(frozen=True)
class InsightResult:
    lots: tuple[ProcurementLot, ...]
    scope_labels: tuple[str, ...]
    findings: tuple[tuple[Finding, Evidence], ...] = ()
    message: str | None = None
    inspected: int = 0
    additional_plots: tuple[InsightView, ...] = ()

    def views(self) -> Iterator[InsightView]:
        details = {}
        roots = {}
        for view in self.additional_plots:
            # Older sessions may have several details or details attached to other details.
            root = roots.get(view.source_plot_id, view.source_plot_id)
            roots[view.plot_id] = root
            details[root] = view if view.source_plot_id == root else replace(view, source_plot_id=root)

        for position, (finding, evidence) in enumerate(self.findings, 1):
            plot_id = f"plot-{position}"
            yield InsightView(plot_id, finding, evidence, self.scope_labels)
            if detail := details.get(plot_id):
                yield detail


@dataclass(frozen=True)
class InsightReply:
    message: str
    updated_display: InsightResult | None = None


@dataclass(frozen=True)
class InsightExchange:
    question: str
    reply: str
    display_revision: int


TOOL_MODELS = {
    "summarize_lots": Summary, "find_coordination": Coordination, "inspect_lots": Records,
    "read_displayed_plot": ReadPlot, "add_related_plot": AddPlot,
}
TOOL_DESCRIPTIONS = {
    "summarize_lots": "Calculate a grouped aggregate or matched year comparison over scoped lots.",
    "find_coordination": "Find similar awarded lots published close together. Shared numbered procedures require an "
                         "explicit question.",
    "inspect_lots": "Inspect a few public records from earlier evidence or the advertised selected_pairs_evidence_id.",
    "read_displayed_plot": "Read exact aggregate values from a currently displayed plot. Filter by dimension key and "
                           "displayed labels. Start at offset 0 and use next_offset for more matching rows.",
    "add_related_plot": "Show one detail beneath the main plot, replacing its existing detail. The source can "
                        "be the main plot or its current detail. Use null evidence_id to reuse the source's "
                        "values, or a current evidence ID for a new related analysis.",
}
TOOLS = [{"type": "function", "name": name, "strict": True, "description": TOOL_DESCRIPTIONS[name],
          "parameters": schema.model_json_schema()} for name, schema in TOOL_MODELS.items()]


def narrow(
    data: AnacData, lots: tuple[ProcurementLot, ...], constraints: list[Constraint],
) -> tuple[tuple[ProcurementLot, ...], tuple[str, ...]]:
    filters: dict[str, set[str]] = {}
    labels = []
    for constraint in constraints:
        dimension = constraint.dimension
        if dimension in filters:
            raise QueryError("Usa un solo filtro per dimensione.")
        catalog = {key: lot.cpv if dimension == "cpv" and lot.cpv else key
                   for lot in lots if (key := data.dimension_value(lot, dimension))}
        values = {resolve_value(value, catalog, dimension) for value in constraint.values}
        filters[dimension] = values
        labels.append(f"{DIMENSION_LABELS[dimension]} · {', '.join(sorted(values))}")
    matching = tuple(lot for lot in lots if all(data.dimension_value(lot, key) in values
                                                for key, values in filters.items()))
    return matching, tuple(labels)


def summarize(data: AnacData, lots: tuple[ProcurementLot, ...], request: Summary) -> Evidence:
    lots, labels = narrow(data, lots, request.filters)
    dimensions = request.group_by
    times = TIME.intersection(dimensions)
    comparison = request.comparison
    delta = comparison in {"year_delta", "year_percent"}
    percent = comparison == "year_percent"
    money = request.metric in MONEY and not percent
    label = METRIC_LABELS[request.metric]
    note = list(labels)
    years = sorted({lot.publication_year for lot in lots})
    cutoff = None
    if comparison != "levels" or ("year" in dimensions and len(years) > 1):
        if len(years) < 2 or (delta and (len(years) != 2 or times or len(dimensions) > 1)):
            raise QueryError("Scegli due anni e al massimo un raggruppamento non temporale per la variazione annuale.")
        cutoff = min(max(lot.published_on[5:] for lot in data.modern if lot.publication_year == year) for year in years)
        lots = tuple(lot for lot in lots if lot.published_on[5:] <= cutoff)
        note.append(f"Anni comparabili fino al {cutoff[3:5]}/{cutoff[:2]}")
        if not delta and not times:
            raise QueryError("Includi l’anno o il trimestre nel raggruppamento dei periodi comparabili.")
    query = Query(metric=request.metric, group_by=["year", *dimensions] if delta else dimensions,
                  filters=[], top_n=None)
    scoped = AnacData(lots, (), {}, {})
    result = aggregate_anac(scoped, {}, query, max_rows=max(ROW_LIMIT, len(lots)))
    rows = result.rows
    if delta:
        values = dict(rows)
        groups = sorted({keys[1:] for keys in values})
        rows = []
        for keys in groups:
            baseline, current = (values.get((str(year), *keys)) for year in years)
            if request.metric not in MONEY:
                baseline, current = baseline or 0, current or 0
            if baseline is None or current is None or (percent and baseline == 0):
                value = None
            else:
                value = (Decimal(current - baseline) * 100 / Decimal(baseline)).quantize(Decimal("0.01")) if percent else current - baseline
            rows.append((keys, value))
        label = f"Variazione {'percentuale ' if percent else ''}dei {label.lower()}"
        note.append(f"{years[1]} rispetto al {years[0]}")
    elif comparison == "levels" and len(times) == 1 and rows and request.sort == "group":
        # Leave gaps for periods absent from the scope or with no reported aggregate.
        rows = trend_rows(result, query)
    if request.sort != "group":
        rows = sorted(rows, key=lambda row: (row[1] is None,
                      (-row[1] if request.sort == "highest" else row[1]) if row[1] is not None else 0, row[0]))
    if request.metric == "award_amount":
        note.append(f"Importo di aggiudicazione disponibile per {len(lots) - result.missing} lotti su {len(lots)}")
    if request.metric == "procedure_count" and times:
        note.append("Una gara può comparire in più periodi se i suoi lotti hanno pubblicazioni diverse")
    partial_quarters = set()
    if "quarter" in times and years:
        endpoints = ([f"{year}-{cutoff}" for year in years] if cutoff
                     else [max(lot.published_on for lot in (data.modern or lots))])
        for endpoint in endpoints:
            year, month, day = map(int, endpoint.split("-"))
            if month % 3 or day < monthrange(year, month)[1]:
                partial_quarters.add(f"{year}-T{(month - 1) // 3 + 1}")
    return Evidence(lots, tuple(dimensions), label, tuple(rows[:request.limit]), result.missing,
                    max(0, len(rows) - request.limit), " · ".join(note), money=money, percent=percent,
                    additive=not delta and request.metric in MONEY | {"lot_count"},
                    partial_quarters=frozenset(partial_quarters))


def coordination(
    data: AnacData, lots: tuple[ProcurementLot, ...], request: Coordination,
    vectors: dict[str, np.ndarray], within_center: bool,
) -> Evidence:
    lots, labels = narrow(data, lots, request.filters)
    note = " · ".join(labels)
    if request.kind == "shared_procedure":
        procedures = defaultdict(list)
        for lot in lots:
            if lot.procedure_id and lot.cost_center.strip():
                procedures[lot.procedure_id].append(lot)
        shared = sorted(((gara, group) for gara, group in procedures.items() if len({l.cost_center for l in group}) > 1),
                        key=lambda item: (-len(item[1]), item[0]))
        rows = tuple(((gara,), len(group)) for gara, group in shared[:ROW_LIMIT])
        details = tuple(lot for _, group in shared[:ROW_LIMIT] for lot in group)
        coverage = f"{len(shared)} gare con più centri di costo su {len(procedures)} gare nel perimetro"
        return Evidence(details, ("Numero di gara",), "Lotti in gare con più centri di costo", rows,
                        omitted=max(0, len(shared) - ROW_LIMIT), note=" · ".join(filter(None, (note, coverage))))

    lots = tuple(lot for lot in lots if lot.outcome == "AGGIUDICATA")
    if not lots:
        raise QueryError("Nessun lotto aggiudicato nel perimetro della ricerca per similarità.")

    groups = defaultdict(list)
    coverage = 0
    for lot in lots:
        vector = vectors.get(content_hash(description(lot.title)))
        if vector is not None:
            coverage += 1
            code = lot.cpv_code.split("-", 1)[0]
            if (len(code) == 8 and code.isascii() and code.isdigit() and code != "99999999"
                    and lot.cost_center.strip() and lot.procedure_id):
                groups[code[:2], lot.contract_type].append((lot, vector))
    if not coverage:
        raise QueryError("Vettori delle descrizioni non disponibili per i lotti in esame.")
    pairs = []
    matches = defaultdict(set)
    for group in groups.values():
        if len(group) < 2:
            continue
        stack = np.stack([vector for _, vector in group])
        indexes = np.argwhere(np.triu(stack @ stack.T >= SIMILARITY_THRESHOLD, k=1))
        dates = [date.fromisoformat(lot.published_on).toordinal() for lot, _ in group]
        for i, j in indexes:
            left, right = group[i][0], group[j][0]
            gap = abs(dates[i] - dates[j])
            if gap > MATCH_DAYS or left.procedure_id == right.procedure_id:
                continue
            if (left.cost_center == right.cost_center) != within_center:
                continue
            similarity = min(1.0, round(float(stack[i] @ stack[j]), 3))
            pairs.append((similarity, gap, left, right))
            matches[left.category].add(left.cig)
            matches[right.category].add(right.cig)
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2].cig, pair[3].cig))
    matched = set().union(*matches.values())
    detail = "Stesso centro" if within_center else "Centri diversi"
    note = " · ".join(filter(None, (note, "Solo lotti aggiudicati", f"{detail} · {len(pairs)} coppie candidate · "
                    f"{len(matched)} CIG distinti · Vettori per {coverage} lotti su {len(lots)} · "
                    f"Fino a {MATCH_DAYS} giorni tra pubblicazioni · Soglia coseno {SIMILARITY_THRESHOLD:.2f}")))
    return Evidence(tuple(lot for lot in lots if lot.cig in matched), ("Categoria CPV",),
                    "Lotti distinti con corrispondenze", tuple(((category,), len(cigs))
                    for category, cigs in sorted(matches.items(), key=lambda item: (-len(item[1]), item[0]))),
                    len(lots) - coverage, note=note, pairs=tuple(pairs[:RECORD_LIMIT]))


def inspect(data: AnacData, lots: tuple[ProcurementLot, ...], request: Records, seen: set[str]) -> list[dict]:
    remaining = RECORD_LIMIT - len(seen)
    if remaining <= 0 or len(request.reason.strip()) < 10:
        raise QueryError("Specifica il dubbio ancora da verificare entro il limite di consultazione.")
    lots, _ = narrow(data, lots, request.filters)
    eligible = (lot for lot in lots if lot.cig not in seen)
    return [
        {"cig": lot.cig, "date": lot.published_on, "description": lot.title[:300], "center": lot.cost_center,
         "cpv": lot.cpv_code, "lot_value_eur": str(lot.lot_amount), "procedure": lot.procedure_id}
        for lot in sorted(eligible, key=lambda lot: (-date.fromisoformat(lot.published_on).toordinal(), lot.cig))
        [:min(request.limit, remaining)]
    ]


def insight_chart(finding: Finding, evidence: Evidence) -> PlotKind:
    if finding.chart == "table":
        return "table"
    if finding.chart == "award_pairs" and evidence.award_pairs:
        return "award_pairs"
    if evidence.pairs and (finding.chart == "pairs" or len(evidence.rows) == 1):
        return "pairs"
    dimensions = evidence.dimensions
    if not dimensions:
        return "metric"
    if finding.chart == "bar":
        return "bar"
    time = TIME.intersection(dimensions)
    if finding.chart == "line" and len(time) == 1:
        series = next((index for index, dimension in enumerate(dimensions) if dimension not in TIME), None)
        if series is None or len({keys[series] for keys, _ in evidence.rows}) <= 12:
            return "line"
    if len(dimensions) == 2 and (finding.chart in {"line", "heatmap"} or bool(time)):
        return "heatmap"
    if len(dimensions) == 1 and time:
        return "line"
    return "bar"


def insight_dimension_label(dimension: str, key: str) -> str:
    if dimension == "quarter":
        year, quarter = key.split("-T")
        return f"T{quarter} {year}"
    return key or "Non indicato"


@dataclass(frozen=True)
class DisplayedPlot:
    plot_id: str
    kind: PlotKind
    dimensions: dict[str, str]
    measures: dict[str, str]
    rows: tuple[tuple[str | int | float | Decimal | None, ...], ...]
    pairs: tuple[SimilarityPair, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        return (*self.dimensions.values(), *self.measures)


def displayed_plot(
    plot_id: str, finding: Finding, evidence: Evidence, *, pair_table_kind: PairChart | None = None,
) -> DisplayedPlot:
    kind = insight_chart(finding, evidence)
    pair_kind = pair_table_kind if kind == "table" else kind
    if pair_kind == "award_pairs":
        pairs = evidence.award_pairs
        days = "Giorni tra le aggiudicazioni"
    elif pair_kind == "pairs" or (kind == "table" and len(evidence.rows) == 1):
        pairs = evidence.pairs
        days = "Giorni"
    else:
        pairs = ()
    if pairs:
        return DisplayedPlot(plot_id, kind, {}, {days: "days", "Similarità coseno": "score"},
                             tuple((gap, score) for score, gap, _, _ in pairs), pairs)
    dimensions = {dimension: DIMENSION_LABELS.get(dimension, dimension) for dimension in evidence.dimensions}
    label = evidence.label + (" (€)" if evidence.money else " (%)" if evidence.percent else "")
    unit = "EUR" if evidence.money else "percent" if evidence.percent else "count"
    rows = tuple(
        (*(insight_dimension_label(dimension, key) for dimension, key in zip(dimensions, keys, strict=True)), value)
        for keys, value in evidence.rows
    )
    return DisplayedPlot(plot_id, kind, dimensions, {label: unit}, rows)


def add_related_plot(
    source: InsightView, request: AddPlot, evidence: dict[str, Evidence], scope_labels: tuple[str, ...], position: int,
) -> InsightView:
    if request.evidence_id is None:
        result = source.evidence
        scope_labels = source.scope_labels
        interpretation = source.finding.interpretation
    else:
        result = evidence.get(request.evidence_id)
        if result is None or not any(value is not None for _, value in result.rows):
            raise QueryError("Calcola prima i dati per il nuovo grafico.")
        interpretation = (request.interpretation or "").strip()
        if not interpretation:
            raise QueryError("Descrivi in breve cosa mostra il nuovo grafico.")
    title = request.title.strip()
    if not title:
        raise QueryError("Dai un titolo al nuovo grafico.")
    finding = Finding(evidence_id=request.evidence_id or source.finding.evidence_id,
                      title=title, interpretation=interpretation, chart=request.chart)
    if insight_chart(finding, result) != request.chart:
        raise QueryError("Questa rappresentazione non è compatibile con i dati. Scegli un altro formato o una tabella.")
    pair_table_kind = None
    if request.chart == "table" and request.evidence_id is None:
        source_kind = insight_chart(source.finding, result)
        if source_kind in ("pairs", "award_pairs"):
            pair_table_kind = source_kind
        else:
            pair_table_kind = source.pair_table_kind
    return InsightView(f"plot-{position}", finding, result, scope_labels, source.plot_id, pair_table_kind)


def read_displayed_plot(plot: DisplayedPlot, request: ReadPlot) -> dict:
    rows = plot.rows
    dimensions = list(plot.dimensions)
    used = set()
    for constraint in request.filters:
        dimension = constraint.dimension
        if dimension not in plot.dimensions or dimension in used:
            raise QueryError("Usa una sola volta ciascuna dimensione presente nel grafico.")
        used.add(dimension)
        index = dimensions.index(dimension)
        values = {normalized_label(value) for value in constraint.values}
        rows = tuple(row for row in rows if normalized_label(str(row[index])) in values)
    stop = request.offset + request.limit
    return {
        "plot_id": plot.plot_id,
        "columns": plot.columns,
        "units": plot.measures,
        "rows": [tuple(str(value) if isinstance(value, Decimal) else value for value in row)
                 for row in rows[request.offset:stop]],
        "total_matching_rows": len(rows),
        "next_offset": stop if stop < len(rows) else None,
    }


def selection_lot_breakdown(lots: tuple[ProcurementLot, ...]) -> dict:
    def counts(values: Iterator[str]) -> dict:
        frequencies = Counter(value.strip() or "Non indicato" for value in values)
        biggest = frequencies.most_common(3)
        return {"principali_per_numero_di_lotti": dict(biggest),
                "lotti_negli_altri_gruppi": len(lots) - sum(count for _, count in biggest)}

    awards = [lot.award_amount for lot in lots if lot.award_amount is not None]
    procedures = Counter(lot.procedure_id for lot in lots if lot.procedure_id)
    return {
        "numero_lotti_distinti": len(lots), "numero_gare_distinte_con_numero": len(procedures),
        "lotti_senza_numero_di_gara": sum(not lot.procedure_id for lot in lots),
        "valore_dei_lotti_eur": str(sum(lot.lot_amount for lot in lots)),
        "lotti_con_importo_di_aggiudicazione": len(awards),
        "importi_di_aggiudicazione_disponibili_eur": str(sum(awards)) if awards else None,
        "per_tipo_di_procedura": counts(lot.procedure for lot in lots),
        "per_centro_di_costo": counts(lot.cost_center for lot in lots),
        "per_codice_CPV": counts(lot.cpv_code for lot in lots),
        "per_esito": counts(lot.outcome for lot in lots),
        "lotti_per_anno_di_pubblicazione": dict(Counter(lot.publication_year for lot in lots)),
        "gare_con_piu_lotti_nella_selezione": {number: count for number, count in procedures.most_common(3)
                                              if count > 1},
    }


def selection_lot_metadata(lot: ProcurementLot) -> dict:
    return {"CIG": lot.cig, "Numero di gara": lot.procedure_id or None, "Tipo di procedura": lot.procedure or None,
            "Centro di costo": lot.cost_center or None, "Codice CPV": lot.cpv_code or None, "Categoria CPV": lot.category,
            "Esito": lot.outcome or None, "Pubblicazione": lot.published_on, "Aggiudicazione": lot.awarded_on or None,
            "Valore del lotto (€)": str(lot.lot_amount),
            "Importo di aggiudicazione (€)": str(lot.award_amount) if lot.award_amount is not None else None}


def selection_commentary_payload(
    context: dict, lots: tuple[ProcurementLot, ...], *, include_largest: bool = True,
) -> str:
    if lots:
        context = {**context, "dettaglio_lotti_selezionati": selection_lot_breakdown(lots)}
        if include_largest:
            largest = sorted(lots, key=lambda lot: (-lot.lot_amount, lot.cig))[:3]
            context["lotti_selezionati_di_maggior_valore"] = [selection_lot_metadata(lot) for lot in largest]
    return json.dumps(context, ensure_ascii=False)


def request_selection_commentary(client: OpenAI, payload: str, usage: TurnUsage) -> str:
    usage.calls += 1
    response = client.responses.create(
        model=MODEL, instructions=SELECTION_GUIDE, input=payload,
        reasoning={"effort": "none"}, max_output_tokens=500,
        store=False, timeout=12,
    )
    if response.usage is not None:
        usage.add(response.usage.model_dump(exclude_unset=True, exclude_none=True))
    if response.status in (None, "completed") and (commentary := response.output_text.strip()):
        return commentary
    reason = response.incomplete_details.reason if response.incomplete_details else None
    raise QueryError(f"Selection commentary returned no usable text (status={response.status}, reason={reason}).")


def explain_plot_selection(
    client: OpenAI, view: InsightView, plot: DisplayedPlot, selection: PlotSelection,
    summary: tuple[str, str], usage: TurnUsage,
    *, selected_lots: tuple[ProcurementLot, ...],
) -> str:
    selected = set(selection.row_indices)
    rows = []
    for index, row in enumerate(plot.rows):
        values = {label: str(value) if isinstance(value, Decimal) else value
                  for label, value in zip(plot.columns, row, strict=True)}
        if plot.pairs:
            _, _, left, right = plot.pairs[index]
            values["Coppia"] = [selection_lot_metadata(lot) if index in selected else
                                {"CIG": lot.cig, "Centro di costo": lot.cost_center, "Categoria CPV": lot.category}
                                for lot in (left, right)]
        rows.append({"selezionata": index in selected, "valori": values})
    evidence = view.evidence
    context = {"titolo": view.finding.title, "grafico": plot.kind, "perimetro": view.scope_labels,
               "unita": plot.measures, "lotti_nel_perimetro": len(evidence.lots), "note": evidence.note,
               "gruppi_omessi": evidence.omitted, "dati_mancanti": evidence.missing,
               "trimestri_parziali": sorted(evidence.partial_quarters), "somma_tra_gruppi_valida": evidence.additive,
               "riepilogo_visibile": summary, "righe_visualizzate": rows}
    payload = selection_commentary_payload(context, selected_lots, include_largest=not plot.pairs)
    return request_selection_commentary(client, payload, usage)


def resolve_plot_selection(
    view: InsightView, plot: DisplayedPlot, selection: PlotSelection,
) -> tuple[tuple[ProcurementLot, ...], dict]:
    indices = sorted({index for index in selection.row_indices if 0 <= index < len(plot.rows)})
    evidence = view.evidence
    if plot.pairs:
        pairs = [plot.pairs[index] for index in indices]
        cigs = {lot.cig for _, _, left, right in pairs for lot in (left, right)}
        lots = tuple(lot for lot in evidence.lots if lot.cig in cigs)
        groups = [{**dict(zip(plot.columns, plot.rows[index], strict=True)), "CIG 1": left.cig, "CIG 2": right.cig}
                  for index, (_, _, left, right) in zip(indices, pairs, strict=True)]
    else:
        keys = {evidence.rows[index][0] for index in indices}
        dimensions = evidence.dimensions
        aliases = {"Numero di gara": "procedure_id", "Categoria CPV": "category"}
        data = AnacData(evidence.lots, (), {}, {})
        lots = tuple(
            lot for lot in evidence.lots
            if tuple(data.dimension_value(lot, aliases.get(dim, dim))
                     for dim in dimensions) in keys
        )
        groups = [dict(zip(dimensions, evidence.rows[index][0], strict=True)) for index in indices]
    return lots, {"plot_id": plot.plot_id, "title": view.finding.title, "groups": groups, "lot_count": len(lots)}


def run_insights(
    client: OpenAI, prompt: str, available: tuple[ProcurementLot, ...], visible: tuple[ProcurementLot, ...],
    scope_labels: tuple[str, ...], vectors: dict[str, np.ndarray], usage: TurnUsage, *,
    exploratory: bool, selected_center: bool, displayed: InsightResult | None = None,
    history: Sequence[InsightExchange] = (), display_revision: int = 0, display_change: str | None = None,
    plot_selection: PlotSelection | None = None,
) -> InsightResult | InsightReply:
    deadline = monotonic() + TURN_SECONDS
    data = AnacData(available, (), {}, {})
    plots: dict[str, DisplayedPlot] = {}
    views: dict[str, InsightView] = {}
    details: dict[str, InsightView] = {}
    detail_updated = False
    next_plot_number = MAX_FINDINGS + 1
    plot_context = []
    if displayed and not exploratory:
        next_plot_number = 1 + max(
            (int(view.plot_id.removeprefix("plot-")) for view in displayed.additional_plots),
            default=MAX_FINDINGS,
        )
        for position, view in enumerate(displayed.views(), 1):
            result = view.evidence
            plot = view.plot()
            plots[plot.plot_id] = plot
            views[plot.plot_id] = view
            if view.source_plot_id:
                details[view.source_plot_id] = view
            plot_context.append({
                "plot_id": plot.plot_id, "position": position, "source_plot_id": view.source_plot_id,
                "title": view.finding.title, "kind": plot.kind,
                "dimensions": plot.dimensions, "measures": plot.measures, "scope": view.scope_labels,
                "note": result.note, "missing": result.missing, "omitted_groups": result.omitted,
                "displayed_rows": len(plot.rows), "similarity_pairs": len(result.pairs),
                "award_date_pairs": len(result.award_pairs),
            })
    active_tools = TOOLS if plots else [
        tool for tool in TOOLS if tool["name"] not in {"read_displayed_plot", "add_related_plot"}
    ]
    selected_lots, selection_context = (), None
    if plot_selection and plot_selection.plot_id in plots:
        plot_id = plot_selection.plot_id
        selected_lots, selection_context = resolve_plot_selection(
            views[plot_id], plots[plot_id], plot_selection,
        )

    def ask(schema, instructions, items, tools=()):
        for attempt in range(2):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise QueryError("Tempo di analisi esaurito. Riprova con una domanda più specifica.")
            usage.calls += 1
            raw = client.responses.with_raw_response.parse(
                model=MODEL, input=items, instructions=instructions, tools=list(tools), text_format=schema,
                reasoning={"effort": "none"}, max_output_tokens=1300, parallel_tool_calls=False,
                store=False, timeout=remaining,
            )
            payload = raw.http_response.json()
            if isinstance(payload, dict):
                usage.add(payload.get("usage"))
                if payload.get("status") != "completed":
                    raise QueryError("L’assistente non ha completato l’analisi. Prova con una domanda più breve.")
            try:
                return raw.parse()
            except ValidationError as error:
                if attempt:
                    raise QueryError("L’assistente non ha restituito una risposta nel formato richiesto.") from error
                instructions += (
                    "\nThe previous response could not be read. If you have enough evidence, return one JSON "
                    "object matching the supplied response schema. Put any explanation in its text fields. "
                    "If you need more evidence, call an available tool."
                )

    def user_item(content):
        return {"role": "user", "content": json.dumps(content, ensure_ascii=False)}

    entry = user_item({"request": prompt, "scope": scope_labels, "exploratory": exploratory,
                       "displayed_plots": plot_context, "display_change": display_change,
                       "selected_plot": selection_context,
                       "chat_history": [{
                           "question": exchange.question, "reply": exchange.reply,
                           "display_changed_since": exchange.display_revision != display_revision,
                       } for exchange in history[-HISTORY_LIMIT:]]})
    locked = visible

    def scope_message(message: str) -> InsightReply | InsightResult:
        return InsightReply(message) if plots else InsightResult(locked, scope_labels, message=message)

    if not exploratory:
        selection = ask(Selection, SCOPE_PROMPT.read_text(encoding="utf-8").rstrip("\n"), [entry]).output_parsed
        if selection is None:
            raise QueryError("Perimetro della domanda non valido.")
        if selection.clarification:
            return scope_message(selection.clarification)
        if selection.use_plot_selection and selection_context:
            selected_cigs = {lot.cig for lot in selected_lots}
            locked = tuple(lot for lot in visible if lot.cig in selected_cigs)
            scope_labels = (*views[plot_selection.plot_id].scope_labels,
                            f"Selezione · {selection_context['title']}")
        try:
            locked, labels = narrow(data, locked, selection.filters)
        except QueryError as error:
            locked = ()
            return scope_message(f"{error} Controlla il testo e la selezione della mappa.")
        scope_labels += labels
        if terms := tuple(normalized_label(term) for term in selection.description_terms if term.strip()):
            locked = tuple(lot for lot in locked if any(term in normalized_label(lot.title) for term in terms))
            scope_labels += ("Oggetto del lotto · " + ", ".join(terms),)
    if not locked:
        return scope_message("Nessun lotto corrisponde al perimetro richiesto.")

    instructions = GUIDE.read_text(encoding="utf-8")
    evidence: dict[str, Evidence] = {}
    inspected: set[str] = set()
    context = {"effective_scope": scope_labels, "lot_count": len(locked), "similarity_available": bool(vectors)}
    selected_pair_lots = ()
    if selection_context and plots[selection_context["plot_id"]].pairs:
        locked_cigs = {lot.cig for lot in locked}
        selected_pair_lots = tuple(lot for lot in selected_lots if lot.cig in locked_cigs)
        if selected_pair_lots:
            context["selected_pairs_evidence_id"] = SELECTED_PAIRS_ID
    items = [entry, user_item(context)]
    index = 0
    retried_findings = False
    while True:
        response = ask(Conclusion, instructions, items, active_tools if index < MAX_CALLS else ())
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            end = response.output_parsed
            if end and ((end.display == "keep" and (exploratory or end.findings or not (end.message or "").strip()))
                        or (end.display == "replace" and detail_updated)):
                correction = (
                    "Return display=replace for this exploratory analysis, using its verified evidence."
                    if exploratory else
                    "Return display=keep with an empty findings list and a non-blank Italian message "
                    "answering the request from the evidence already supplied."
                )
                previous_reply = {"role": "assistant", "content": end.model_dump_json()}
                end = ask(Conclusion, f"{instructions}\n{correction}", [*items, previous_reply]).output_parsed
            if end is None:
                raise QueryError("Risposta dell’assistente non valida.")
            if end.display == "keep":
                if exploratory or end.findings or not end.message or not end.message.strip():
                    raise QueryError("La risposta di approfondimento non è valida.")
                updated = None
                if detail_updated and displayed:
                    updated = replace(displayed, additional_plots=tuple(details.values()))
                return InsightReply(end.message.strip(), updated)
            if detail_updated:
                raise QueryError("Per aggiornare un dettaglio, mantieni i grafici di origine.")
            findings = []
            seen = set()
            rejected = []
            for finding in end.findings:
                result = evidence.get(finding.evidence_id)
                if result is None or finding.evidence_id in seen or not any(v is not None for _, v in result.rows):
                    rejected.append(finding.evidence_id)
                    continue
                if finding.chart in ("pairs", "award_pairs") and insight_chart(finding, result) != finding.chart:
                    raise QueryError("Non ci sono coppie con le date necessarie per questo grafico.")
                seen.add(finding.evidence_id)
                findings.append((finding, result))
            if rejected and not retried_findings:
                items.append({"role": "assistant", "content": end.model_dump_json()})
                items.append(user_item({
                    "finding_validation": {
                        "accepted_evidence_ids": sorted(seen),
                        "rejected_evidence_ids": rejected,
                        "reason": "The IDs are missing from this request's tool results, repeated, or have no values.",
                        "correction": "Keep the accepted findings. Correct or replace the rejected findings "
                                      "using relevant evidence within the effective scope.",
                    },
                }))
                retried_findings = True
                continue
            message = end.message
            if rejected:
                message = None if findings else "Non è stato possibile verificare un risultato per questa richiesta."
            return InsightResult(locked, scope_labels, tuple(findings), message, len(inspected))
        if len(calls) != 1 or calls[0].name not in TOOL_MODELS or index == MAX_CALLS:
            raise QueryError("Richiesta di analisi non valida.")
        call = calls[0]
        try:
            request = TOOL_MODELS[call.name].model_validate_json(call.arguments)
            evidence_id = f"risultato-{index + 1}"
            if isinstance(request, AddPlot):
                source_view = views.get(request.source_plot_id)
                if displayed is None or source_view is None:
                    raise QueryError("Il grafico di origine non è visualizzato.")
                root_id = source_view.source_plot_id or source_view.plot_id
                view = add_related_plot(source_view, request, evidence, scope_labels, next_plot_number)
                view = replace(view, source_plot_id=root_id)
                plot = view.plot()
                previous = details.get(root_id)
                if previous:
                    del views[previous.plot_id]
                    del plots[previous.plot_id]
                details[root_id] = view
                views[view.plot_id] = view
                plots[view.plot_id] = plot
                detail_updated = True
                next_plot_number += 1
                output = {"plot_id": view.plot_id, "source_plot_id": root_id, "kind": request.chart,
                          "replaced_plot_id": previous.plot_id if previous else None}
            elif isinstance(request, ReadPlot):
                plot = plots.get(request.plot_id)
                if plot is None:
                    raise QueryError("Il grafico richiesto non è visualizzato.")
                output = read_displayed_plot(plot, request)
            elif isinstance(request, Records):
                if request.evidence_id == SELECTED_PAIRS_ID and selected_pair_lots:
                    records_scope = selected_pair_lots
                elif previous := evidence.get(request.evidence_id):
                    records_scope = previous.lots
                else:
                    raise QueryError("Prima calcola un aggregato su cui basare la verifica.")
                records = inspect(data, records_scope, request, inspected)
                inspected.update(record["cig"] for record in records)
                output = {"records": records, "remaining": RECORD_LIMIT - len(inspected)}
            else:
                if isinstance(request, Summary):
                    result = summarize(data, locked, request)
                else:
                    if exploratory and request.kind == "shared_procedure":
                        raise QueryError("Le gare condivise si verificano su domanda esplicita.")
                    centers = {lot.cost_center for lot in locked if lot.cost_center.strip()}
                    result = coordination(data, locked, request, vectors, selected_center or len(centers) == 1)
                evidence[evidence_id] = result
                output = result.payload(evidence_id)
        except (ValidationError, QueryError) as error:
            output = {"error": str(error) if isinstance(error, QueryError) else "Parametri non validi."}
        items.extend(response.output)
        items.append({"type": "function_call_output", "call_id": call.call_id,
                      "output": json.dumps(output, ensure_ascii=False)})
        index += 1
