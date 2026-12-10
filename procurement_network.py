"""Prepare the category-to-awardee network for the browser."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import cos, pi, sin, sqrt, tau
from typing import Literal

from procurement import CPV_GROUPS, UNCLASSIFIED_CPV, ProcurementLot

CATEGORY_PALETTE = (
    "#4c78a8", "#f28e2b", "#59a14f", "#e15759", "#8e5c9e", "#8a7567", "#df75b2",
    "#6c7889", "#a69529", "#299a9e", "#739bc4", "#bc6030", "#79a94f", "#bd525e",
)
CPV_CATEGORY_COLORS = {
    category: CATEGORY_PALETTE[index % len(CATEGORY_PALETTE)]
    for index, category in enumerate(sorted([*CPV_GROUPS, UNCLASSIFIED_CPV]))
}

AwardeeLinks = Literal["all", "category_only", "none"]
NetworkEntity = Literal["awardee", "category", "cost_center"]


@dataclass(frozen=True)
class NetworkSelection:
    kind: NetworkEntity
    key: str


@dataclass(frozen=True)
class NetworkFocus(NetworkSelection):
    mode: Literal["filter", "highlight"]


@dataclass(frozen=True)
class NetworkView:
    show_cost_centers: bool = False
    focus: NetworkFocus | None = None
    awardee_links: AwardeeLinks = "all"


@dataclass(frozen=True)
class NetworkDetails:
    view: NetworkView
    lots: Sequence[ProcurementLot]
    links: dict[str, set[str]]
    awardee: str | None
    periods: Sequence[tuple[int, int]]
    analysis_focus: Sequence[NetworkSelection] = ()


def focus_lots(
    lots: Sequence[ProcurementLot], links: dict[str, set[str]], focus: NetworkSelection,
) -> list[ProcurementLot]:
    if focus.kind == "awardee":
        return [lot for lot in lots if focus.key in links.get(lot.cig, ())]
    return [lot for lot in lots if getattr(lot, focus.kind) == focus.key]


def network_lots(
    lots: Sequence[ProcurementLot], links: dict[str, set[str]], awardee: str | None, view: NetworkView,
) -> tuple[Sequence[ProcurementLot], str | None]:
    focus = view.focus
    if focus is None or focus.mode != "filter":
        return lots, awardee
    if focus.kind == "awardee":
        if awardee not in (None, focus.key):
            return [], awardee
        awardee = focus.key
    return focus_lots(lots, links, focus), awardee


def selected_network_lots(
    lots: Sequence[ProcurementLot], links: dict[str, set[str]], awardee: str | None,
    view: NetworkView, selection: NetworkSelection,
) -> list[ProcurementLot]:
    if selection.kind == "cost_center" and (not view.show_cost_centers or not selection.key.strip()):
        return []
    if selection.kind == "awardee" and awardee not in (None, selection.key):
        return []
    return focus_lots(lots, links, selection)


def detail_totals(
    lots: Sequence[ProcurementLot],
) -> dict[tuple[int, int], dict[str, Decimal | int]]:
    totals: dict[tuple[int, int], dict[str, Decimal | int]] = {}
    for lot in {lot.cig: lot for lot in lots}.values():
        row = totals.setdefault(publication_quarter(lot), {"lot_count": 0, "lot_amount": Decimal(0)})
        row["lot_count"] += 1
        row["lot_amount"] += lot.lot_amount
    return totals


def publication_quarter(lot: ProcurementLot) -> tuple[int, int]:
    return lot.publication_year, (int(lot.published_on[5:7]) - 1) // 3 + 1


def quarter_range(lots: Sequence[ProcurementLot], years: Sequence[int]) -> list[tuple[int, int]]:
    first, last = min(map(publication_quarter, lots)), max(map(publication_quarter, lots))
    return [
        (year, quarter)
        for year in range(first[0], last[0] + 1)
        for quarter in range(1, 5)
        if first <= (year, quarter) <= last and (not years or year in years)
    ]


def awardee_counts(
    lots: Sequence[ProcurementLot], links: dict[str, set[str]], awardee: str | None,
) -> Counter[tuple[str, str]]:
    return Counter(
        (lot.category, provider) for lot in lots for provider in links.get(lot.cig, ())
        if awardee is None or awardee == provider
    )


def category_amounts(
    lots: Sequence[ProcurementLot], measure: str, format_amount: Callable[[Decimal | int], str],
) -> list[dict]:
    groups: dict[str, list[ProcurementLot]] = defaultdict(list)
    for lot in lots:
        groups[lot.category].append(lot)
    categories = []
    for category, group in sorted(groups.items()):
        values = [value for lot in group if (value := getattr(lot, measure)) is not None]
        total = sum(values)
        categories.append({
            "category": category,
            "color": CPV_CATEGORY_COLORS[category],
            "lots": len(group),
            "amount": float(total),
            "amount_label": format_amount(total) if values else "Non disponibile",
            "reported": len(values),
        })
    return categories


def coverage(lots: Sequence[ProcurementLot], links: dict[str, set[str]]) -> dict[str, int]:
    return {
        "lots": len(lots),
        "linked": sum(lot.cig in links for lot in lots),
        "reported": sum(lot.award_amount is not None for lot in lots),
    }


def network_data(
    categories: list[dict[str, str | float | int]],
    counts: Counter[tuple[str, str]],
    names: dict[str, str],
    amount_label: str,
    snapshots: Sequence[tuple[str, list[dict], Counter[tuple[str, str]], dict[str, int]]] = (),
    *,
    details: NetworkDetails | None = None,
) -> dict:
    # Each supplier appears once, near the category where it won the most lots.
    supplier_totals: Counter[str] = Counter()
    primary: dict[str, tuple[int, str]] = {}
    for (category, supplier), count in counts.items():
        supplier_totals[supplier] += count
        primary[supplier] = max((count, category), primary.get(supplier, (0, "")))
    clusters: dict[str, list[str]] = defaultdict(list)
    for supplier, (_, category) in primary.items():
        clusters[category].append(supplier)

    category_positions = {}
    supplier_indices = {}
    category_marks = []
    supplier_nodes = []
    max_amount = max(abs(float(node["amount"])) for node in categories) or 1
    max_wins = max(supplier_totals.values(), default=1)
    start = -pi / 2
    for node in categories:
        category = str(node["category"])
        suppliers = sorted(clusters[category], key=lambda key: (-supplier_totals[key], names[key].casefold(), key))
        span = tau * (0.6 / len(categories) + 0.4 * len(suppliers) / max(len(supplier_totals), 1))
        if not supplier_totals:
            span = tau / len(categories)
        angle = start + span / 2
        radius = 0 if len(categories) == 1 else 0.37
        x, y = radius * cos(angle), radius * sin(angle)
        category_positions[category] = len(category_marks)
        amount = abs(float(node["amount"]))
        category_marks.append({
            **node, "x": x, "y": y, "z": 0.1 * sin(2 * angle),
            "color": node.get("color", CATEGORY_PALETTE[len(category_marks) % len(CATEGORY_PALETTE)]),
            "area": 2400 * amount / max_amount or 28,
        })

        for index, supplier in enumerate(suppliers):
            # Spread points across the sector, using a low-discrepancy phase to keep neighbors apart.
            direction = start + span * (0.04 + 0.92 * ((index * 0.61803398875 + 0.5) % 1))
            radius = sqrt(0.52**2 + (0.97**2 - 0.52**2) * (index + 0.5) / len(suppliers))
            x, y = radius * cos(direction), radius * sin(direction)
            supplier_id = len(supplier_nodes)
            supplier_indices[supplier] = supplier_id
            supplier_nodes.append({
                "key": supplier,
                "name": names[supplier],
                "wins": supplier_totals[supplier],
                "area": 460 * supplier_totals[supplier] / max_wins,
                "x": x,
                "y": y,
                "z": 0.2 * sin(index * 2.4 + direction),
            })
        start += span

    edges = [
        {"category": category_positions[category], "supplier": supplier_indices[supplier], "wins": wins}
        for (category, supplier), wins in counts.items()
    ]
    timeline = []
    for label, category_totals, period_counts, period_coverage in snapshots:
        by_category = {row["category"]: row for row in category_totals}
        wins_by_supplier: Counter[str] = Counter()
        for (_, supplier), wins in period_counts.items():
            wins_by_supplier[supplier] += wins
        timeline.append({
            "label": label,
            "coverage": period_coverage,
            "categories": [by_category.get(node["category"]) for node in category_marks],
            "suppliers": [wins_by_supplier[supplier] for supplier in supplier_indices],
            "edges": [period_counts[key] for key in counts],
        })
    graph = {
        "categories": category_marks, "suppliers": supplier_nodes, "edges": edges,
        "amountLabel": amount_label, "timeline": timeline,
    }
    if details:
        add_network_details(graph, details, category_positions, supplier_indices)
    return graph


def add_network_details(
    graph: dict, details: NetworkDetails, categories: dict[str, int], suppliers: dict[str, int],
) -> None:
    if details.view.awardee_links == "none":
        graph["edges"] = []
        for frame in graph["timeline"]:
            frame["edges"] = []

    centers = sorted({lot.cost_center for lot in details.lots if lot.cost_center.strip()}, key=str.casefold)
    center_indices = {name: index for index, name in enumerate(centers)} if details.view.show_cost_centers else {}
    focus = details.view.focus
    node_indices = {
        "awardee": ("supplier", suppliers),
        "category": ("category", categories),
        "cost_center": ("center", center_indices),
    }
    if focus and focus.mode == "highlight":
        kind, indices = node_indices[focus.kind]
        if focus.key in indices:
            graph["focus"] = {"kind": kind, "index": indices[focus.key]}
    if details.analysis_focus:
        graph["analysisFocus"] = [
            {"kind": kind, "index": indices[target.key]}
            for target in details.analysis_focus
            for kind, indices in (node_indices[target.kind],)
            if target.key in indices
        ]
    if not center_indices:
        return

    center_counts: Counter[int] = Counter()
    edge_counts: Counter[tuple[int, str, int]] = Counter()
    quarter_centers: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    quarter_edges: dict[tuple[int, int], Counter[tuple[int, str, int]]] = defaultdict(Counter)
    for lot in {lot.cig: lot for lot in details.lots}.values():
        if lot.cost_center not in center_indices:
            continue
        center = center_indices[lot.cost_center]
        period = publication_quarter(lot)
        center_counts[center] += 1
        quarter_centers[period][center] += 1
        targets = [("category", categories[lot.category])]
        if details.view.awardee_links == "all":
            targets.extend(
                ("supplier", suppliers[provider]) for provider in sorted(details.links.get(lot.cig, ()))
                if provider in suppliers and (details.awardee is None or provider == details.awardee)
            )
        for kind, target in targets:
            key = center, kind, target
            edge_counts[key] += 1
            quarter_edges[period][key] += 1

    max_lots = max(center_counts.values(), default=1)
    nodes = []
    for index, name in enumerate(centers):
        angle = index * tau * 0.38196601125
        radius = 0.13 + 0.35 * sqrt((index + 0.5) / len(centers))
        nodes.append({
            "name": name, "lots": center_counts[index], "area": 36 + 192 * center_counts[index] / max_lots,
            "x": radius * cos(angle), "y": radius * sin(angle), "z": 0.19 * cos(angle * 2),
        })
    edge_keys = sorted(edge_counts)
    graph["centers"] = nodes
    graph["centerEdges"] = [
        {"center": center, "kind": kind, "target": target, "lots": edge_counts[center, kind, target]}
        for center, kind, target in edge_keys
    ]
    for frame, period in zip(graph["timeline"], details.periods, strict=True):
        frame["centers"] = [quarter_centers[period][index] for index in range(len(centers))]
        frame["centerEdges"] = [quarter_edges[period][key] for key in edge_keys]
