import csv
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path

from procurement import read_awardees, read_procurement

SOURCE = Path(__file__).resolve().parents[1] / "datasets" / "ANAC_Comune_di_Genova_2024-2026.csv"
AWARDEES = SOURCE.with_name("ANAC_Aggiudicatari_Comune_di_Genova_2024-2026.csv")


class ProcurementTests(unittest.TestCase):
    def test_anac_source_preserves_rows_and_missing_awards(self):
        lots = read_procurement(SOURCE)
        awards = [lot.award_amount for lot in lots if lot.award_amount is not None]
        with SOURCE.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        expected_awards = [Decimal(row["importo_aggiudicazione_eur"]) for row in rows
                           if row["importo_aggiudicazione_eur"] != ""]
        self.assertEqual(len(lots), len(rows))
        self.assertEqual(len({lot.cig for lot in lots}), len(rows))
        self.assertEqual(Counter(lot.publication_year for lot in lots),
                         Counter(int(row["anno_pubblicazione"]) for row in rows))
        self.assertEqual(sum(lot.lot_amount for lot in lots), sum(Decimal(row["importo_lotto_eur"]) for row in rows))
        self.assertEqual(awards, expected_awards)
        self.assertIn(Decimal("0"), awards)

    def test_awardees_link_to_distinct_lots_and_categories(self):
        lots = {lot.cig: lot for lot in read_procurement(SOURCE)}
        links, names = read_awardees(AWARDEES)
        self.assertEqual(len(names), 1_467)
        self.assertEqual(len(links), 3_534)
        self.assertEqual(sum(map(len, links.values())), 4_247)
        self.assertEqual(sum(len(awardees) > 1 for awardees in links.values()), 293)
        self.assertTrue(links.keys() <= lots.keys())
        self.assertEqual(len({lot.category for lot in lots.values()}), 14)
        self.assertEqual(sum(lot.category == "CPV non classificato" for lot in lots.values()), 212)
