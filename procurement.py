"""Read the municipality's ANAC procurement export."""

import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path


CPV_GROUPS = {
    "Edilizia, impianti e manutenzione": "14 42 44 45 50 51",
    "Progettazione e ingegneria": "71",
    "Informatica, ufficio e telecomunicazioni": "30 32 48 64 72",
    "Servizi professionali e promozione": "66 73 75 79",
    "Ambiente, verde e pulizia": "03 16 24 77 90",
    "Istruzione e formazione": "80",
    "Sanità e assistenza sociale": "33 85",
    "Cultura e sport": "22 37 92",
    "Mobilità e logistica": "34 60 63",
    "Energia e utenze": "09 65 76",
    "Ristorazione e ospitalità": "15 55",
    "Forniture, arredi e sicurezza": "18 19 31 35 38 39",
    "Altri servizi": "98",
}
UNCLASSIFIED_CPV = "CPV non classificato"
CATEGORY_BY_DIVISION = {
    division: category for category, divisions in CPV_GROUPS.items() for division in divisions.split()
}


@dataclass(frozen=True)
class ProcurementLot:
    cig: str
    published_on: str
    publication_year: int
    title: str
    contract_type: str
    procedure: str
    cost_center: str
    cpv_code: str
    cpv: str
    outcome: str
    lot_amount: Decimal
    award_amount: Decimal | None
    procedure_id: str = ""
    procedure_title: str = ""
    awarded_on: str = ""

    @property
    def category(self) -> str:
        return CATEGORY_BY_DIVISION.get(self.cpv_code[:2], UNCLASSIFIED_CPV)


FIELDS = {
    "cig", "data_pubblicazione", "anno_pubblicazione", "oggetto_lotto",
    "tipo_contratto", "procedura", "centro_di_costo", "codice_cpv_prevalente", "descrizione_cpv_prevalente",
    "esito_cig", "importo_lotto_eur", "importo_aggiudicazione_eur",
}


def read_procurement(path: Path) -> list[ProcurementLot]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not FIELDS.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonne ANAC mancanti in {path.name}.")
        lots = []
        for row in reader:
            try:
                lot_amount = Decimal(row["importo_lotto_eur"])
                award_text = row["importo_aggiudicazione_eur"]
                award_amount = Decimal(award_text) if award_text != "" else None
                if not lot_amount.is_finite() or (award_amount is not None and not award_amount.is_finite()):
                    raise ValueError("Importo non finito.")
                lots.append(ProcurementLot(
                    cig=row["cig"].strip().upper(),
                    published_on=row["data_pubblicazione"],
                    publication_year=int(row["anno_pubblicazione"]),
                    title=row["oggetto_lotto"],
                    contract_type=row["tipo_contratto"],
                    procedure=row["procedura"],
                    cost_center=row["centro_di_costo"],
                    cpv_code=row["codice_cpv_prevalente"].strip(),
                    cpv=row["descrizione_cpv_prevalente"],
                    outcome=row["esito_cig"],
                    lot_amount=lot_amount,
                    award_amount=award_amount,
                    procedure_id=(row.get("numero_gara") or "").strip(),
                    procedure_title=(row.get("oggetto_gara") or "").strip(),
                    awarded_on=(row.get("data_aggiudicazione") or "").strip(),
                ))
            except (AttributeError, TypeError, ValueError, InvalidOperation) as error:
                raise ValueError(f"Dati ANAC non validi alla riga {reader.line_num} di {path.name}.") from error
    return lots


def _awardee_rows(path: Path) -> Iterator[tuple[str, str, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not {"cig", "codice_fiscale", "denominazione"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonne degli aggiudicatari mancanti in {path.name}.")
        for row in reader:
            cig = (row["cig"] or "").strip().upper()
            provider_id = (row["codice_fiscale"] or "").strip().upper()
            if not cig or not provider_id or row["denominazione"] is None:
                raise ValueError(f"Aggiudicatario incompleto alla riga {reader.line_num} di {path.name}.")
            yield cig, provider_id, row


def read_awardees(path: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Index awardees by CIG and label them using their most frequent published name."""
    links: dict[str, set[str]] = defaultdict(set)
    names: dict[str, Counter[str]] = defaultdict(Counter)
    for cig, provider_id, row in _awardee_rows(path):
        links[cig].add(provider_id)
        name = row["denominazione"].strip()
        if name:
            names[provider_id][name] += 1

    labels = {
        provider_id: max(names[provider_id], key=lambda name: (names[provider_id][name], name))
        if names[provider_id] else "Denominazione non disponibile"
        for provider_id in sorted(set().union(*links.values()))
    }
    counts = Counter(name.casefold() for name in labels.values())
    occurrences: Counter[str] = Counter()
    for provider_id, name in labels.items():
        key = name.casefold()
        if counts[key] > 1:
            occurrences[key] += 1
            labels[provider_id] = f"{name} ({occurrences[key]})"
    return dict(links), labels


def winning_pairs(path: Path, awarded_cigs: set[str]) -> dict[tuple[str, str], list[str]]:
    """Group distinct awarded CIGs by the published lead and member identities."""
    roles: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"MANDATARIA": set(), "MANDANTE": set()})
    for cig, provider_id, row in _awardee_rows(path):
        role = (row.get("ruolo") or "").strip().upper()
        if cig in awarded_cigs and role in {"MANDATARIA", "MANDANTE"}:
            roles[cig][role].add(provider_id)
    pairs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cig, group in sorted(roles.items()):
        for lead in group["MANDATARIA"]:
            for member in group["MANDANTE"] - {lead}:
                pairs[lead, member].append(cig)
    return dict(pairs)


def supply_lot_comparisons(
    lots: Sequence[ProcurementLot], links: dict[str, set[str]], *, by_award: bool,
    contract_type: str = "FORNITURE",
) -> dict[tuple[tuple[int, int], str], list[tuple[int, ProcurementLot, ProcurementLot]]]:
    """Find distinct lots with the same CPV and disjoint awardee identities."""
    groups: dict[tuple[tuple[int, int], str], list[ProcurementLot]] = defaultdict(list)
    for lot in lots:
        day = lot.awarded_on if by_award else lot.published_on
        code = lot.cpv_code.split("-", 1)[0]
        if (
            lot.contract_type == contract_type and lot.outcome == "AGGIUDICATA"
            and links.get(lot.cig) and day and code.isascii() and code.isdigit()
            and len(code) == 8 and code != "99999999"
        ):
            period = int(day[:4]), (int(day[5:7]) - 1) // 3 + 1
            groups[period, code].append(lot)

    comparisons: dict[tuple[tuple[int, int], str], list[tuple[int, ProcurementLot, ProcurementLot]]] = defaultdict(list)
    for key, group in groups.items():
        titles = {lot.cig: " ".join(re.findall(r"[^\W_]+", lot.title.casefold())) for lot in group}
        for left, right in combinations(sorted(group, key=lambda lot: lot.cig), 2):
            if left.cig == right.cig or not links[left.cig].isdisjoint(links[right.cig]):
                continue
            first, second = titles[left.cig], titles[right.cig]
            level = 0
            if first and second:
                if first == second:
                    level = 2
                else:
                    similarity = SequenceMatcher(None, first, second, autojunk=False)
                    if similarity.quick_ratio() >= 0.75 and similarity.ratio() >= 0.75:
                        level = 1
            comparisons[key].append((level, left, right))
    return dict(comparisons)
