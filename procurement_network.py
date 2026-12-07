"""Prepare the category-to-awardee network for the browser."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from decimal import Decimal
from math import cos, pi, sin, sqrt, tau

from procurement import ProcurementLot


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
    return {
        "categories": category_marks, "suppliers": supplier_nodes, "edges": edges,
        "amountLabel": amount_label, "timeline": timeline,
    }
