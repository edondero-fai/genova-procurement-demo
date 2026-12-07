"""Join and count the Genoa procurement pilot records."""

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from procurement_network import network_data

PILOT_FILES = (
    "Genova_Appalti_Arricchimento_Pilota.csv",
    "Genova_Appalti_Offerte_Pilota.csv",
    "Genova_Appalti_Prezzi_Unitari_Pilota.csv",
)
PURCHASE_TYPES = {"contratto_applicativo", "contratto_appalto", "acquisto_post_noleggio"}
FAMILIES = {
    "B6C7F67E56": "Carta per fotocopie",
    "B74CDCBF1E": "Carta per fotocopie",
    "BAECF96EF2": "Carta per fotocopie",
    "BBA65B24F2": "Carta per fotocopie",
    "A06FE1BEB3": "Servizi per parchi e spazi pubblici",
    "BBE08C7F5A": "Segnaletica stradale",
    "BB9CF18D2B": "Attrezzature informatiche",
    "B5E2D390FE": "Servizi taxi",
    "B7FA251490": "Servizi taxi",
    "BC225CDADC": "Servizi taxi",
    "ZF439C1C7A": "Prodotti per la pulizia",
    "Z3D3AE7A81": "Prodotti per la pulizia",
}
PILOT_FIELDS = (
    "cig", "oggetto_sintetico", "tipo_record", "cig_accordo_quadro", "data_pubblicazione_anac",
    "data_pubblicazione_esito_comune", "aggiudicatario", "importo_aggiudicazione_eur", "data_aggiudicazione",
    "presente_dataset_base", "fonte_cig_e_quadro", "fonte_aggiudicatario", "fonte_importo_e_data_aggiudicazione", "note",
)
OFFER_FIELDS = (
    "cig", "posizione_graduatoria_provvisoria", "offerente", "ribasso_dichiarato_pct", "confrontabile_nel_demo",
    "esito_offerta", "fonte_url",
)
PRICE_FIELDS = (
    "cig", "voce_id", "descrizione", "fornitore", "unita", "quantita", "prezzo_unitario_eur",
    "totale_riga_eur", "tipo_prezzo", "iva_inclusa", "fonte_url",
)


@dataclass(frozen=True)
class PilotLot:
    row: dict[str, str]
    series_date: date
    provider: str | None

    @property
    def cig(self) -> str:
        return self.row["cig"]

    @property
    def family(self) -> str:
        return FAMILIES.get(self.cig, "Da classificare")

    @property
    def quarter(self) -> tuple[int, int]:
        return self.series_date.year, (self.series_date.month - 1) // 3 + 1

    @property
    def is_purchase(self) -> bool:
        return self.row["tipo_record"] in PURCHASE_TYPES


def read_rows(path: Path, fields: tuple[str, ...], identity: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Colonne del pilota mancanti in {path.name}.")
        rows, seen = [], set()
        for row in reader:
            if None in row or any(row[field] is None for field in fields):
                raise ValueError(f"Riga incompleta in {path.name}: {reader.line_num}.")
            row["cig"] = row["cig"].strip().upper()
            key = tuple(row[field] for field in identity)
            if not all(key) or key in seen:
                raise ValueError(f"Chiave assente o ripetuta in {path.name}: {reader.line_num}.")
            seen.add(key)
            rows.append(row)
        return rows


def read_pilot(
    files: tuple[Path, Path, Path], anac_links: dict[str, set[str]], anac_names: dict[str, str],
) -> tuple[list[PilotLot], dict[str, str], list[dict[str, str]], list[dict[str, str]]]:
    enrichment, offers, prices = files
    lots, names = [], {}
    for row in read_rows(enrichment, PILOT_FIELDS, ("cig",)):
        cig = row["cig"]
        row["cig_accordo_quadro"] = row["cig_accordo_quadro"].strip().upper()
        series_date = (
            row["data_pubblicazione_anac"] or row["data_pubblicazione_esito_comune"]
            or row.get("data_comunicazione_smartcig")
        )
        if not series_date:
            raise ValueError(f"Data della serie assente per {cig}.")
        if amount := row["importo_aggiudicazione_eur"]:
            try:
                if not Decimal(amount).is_finite():
                    raise InvalidOperation
            except InvalidOperation as error:
                raise ValueError(f"Importo di aggiudicazione non valido per {cig}.") from error
        provider = None
        name = row["aggiudicatario"].strip()
        if name:
            matches = {
                provider_id for provider_id in anac_links.get(cig, ())
                if anac_names[provider_id].casefold() == name.casefold()
            }
            if len(matches) == 1:
                provider = next(iter(matches))
                names[provider] = anac_names[provider]
            else:
                # Name-only identities stay scoped to the CIG until they can be verified.
                provider = f"pilota:{cig}"
                names[provider] = name
        lots.append(PilotLot(row, date.fromisoformat(series_date), provider))

    # Keep similarly named supplier options distinguishable without exposing tax IDs.
    duplicates = Counter(name.casefold() for name in names.values())
    for lot in lots:
        if lot.provider is not None and lot.provider.startswith("pilota:"):
            name = names[lot.provider]
            names[lot.provider] = f"{name} · {lot.cig}" if duplicates[name.casefold()] > 1 else name
    offer_rows = read_rows(offers, OFFER_FIELDS, ("cig", "offerente"))
    price_rows = read_rows(prices, PRICE_FIELDS, ("cig", "voce_id"))
    orphaned = {row["cig"] for row in [*offer_rows, *price_rows]} - {lot.cig for lot in lots}
    if orphaned:
        raise ValueError(f"CIG senza record nel pilota: {', '.join(sorted(orphaned))}")
    return lots, names, offer_rows, price_rows


def purchase_network(lots: list[PilotLot], names: dict[str, str], scope: list[PilotLot]) -> dict:
    def snapshot(rows: list[PilotLot]):
        families = Counter(lot.family for lot in rows)
        categories = [
            {"category": family, "lots": count, "amount": count, "amount_label": str(count), "reported": count}
            for family, count in sorted(families.items())
        ]
        counts = Counter((lot.family, lot.provider) for lot in rows if lot.provider is not None)
        coverage = {
            "lots": len(rows),
            "linked": sum(lot.provider is not None for lot in rows),
            "reported": sum(bool(lot.row["importo_aggiudicazione_eur"]) for lot in rows),
        }
        return categories, counts, coverage

    def quarter_label(quarter: tuple[int, int]) -> str:
        return f"T{quarter[1]} {quarter[0]}"

    first, last = min(lot.quarter for lot in scope), max(lot.quarter for lot in scope)
    years = {lot.series_date.year for lot in scope}
    periods = [
        (year, quarter)
        for year in sorted(years) for quarter in range(1, 5)
        if first <= (year, quarter) <= last
    ]
    snapshots = [
        (quarter_label(period), *snapshot([lot for lot in lots if lot.quarter == period]))
        for period in periods
    ]
    categories, counts, coverage = snapshot(lots)
    graph = network_data(categories, counts, names, "Acquisti per CIG", snapshots)
    graph["coverage"] = coverage
    graph["purchaseFrequency"] = True
    graph["purchaseLots"] = [
        {
            "cig": lot.cig,
            "family": lot.family,
            "supplier": names.get(lot.provider),
            "period": quarter_label(lot.quarter),
            "title": lot.row["oggetto_sintetico"],
        }
        for lot in sorted(lots, key=lambda lot: (lot.series_date, lot.cig))
    ]
    return graph
