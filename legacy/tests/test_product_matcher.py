import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from product_matcher.matching import (
    ProductMatcher,
    build_clusters,
    score_pair,
)
from product_matcher.runner import load_products, run_matcher
from product_matcher.normalization import (
    extract_attributes,
    normalize_sku,
    normalize_title,
)


def product(
    shop,
    title,
    sku=None,
    brand=None,
    top_category="Informatique",
    price=1000,
    specifications=None,
):
    return {
        "shop": shop,
        "url": f"https://example.test/{shop}/{normalize_sku(sku or title)}",
        "title": title,
        "sku": sku,
        "brand": brand,
        "top_category": top_category,
        "low_category": "Ordinateur Portable",
        "subcategory": "Pc Portable",
        "price": price,
        "specifications": specifications or {},
        "overview": None,
    }


class NormalizationTests(unittest.TestCase):
    def test_normalize_sku_removes_punctuation_and_case(self):
        self.assertEqual(normalize_sku(" 82LX-00H3 fg "), "82LX00H3FG")

    def test_normalize_title_standardizes_units_and_word_order_tokens(self):
        title = normalize_title("PC Portable Lenovo / 16 GB / 512 Go SSD - Gris")
        self.assertIn("16go", title)
        self.assertIn("512go", title)
        self.assertNotIn("/", title)

    def test_extract_attributes_detects_core_specs(self):
        attrs = extract_attributes(
            "PC Portable ASUS TUF A15 Ryzen 5 7535HS RTX 2050 8Go 512 Go SSD Noir"
        )
        self.assertIn("7535hs", attrs["model_tokens"])
        self.assertEqual(attrs["ram_gb"], 8)
        self.assertEqual(attrs["storage_gb"], 512)
        self.assertEqual(attrs["color"], "noir")


class ScoringTests(unittest.TestCase):
    def test_same_sku_same_brand_auto_matches(self):
        left = product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "82LX00H3FG", "Lenovo")
        right = product("spacenet", "Pc Portable Lenovo IdeaPad 1 8 Go 256 Go", "82LX-00H3-FG", "LENOVO")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "match")
        self.assertEqual(result.method, "sku")
        self.assertGreaterEqual(result.confidence, 0.98)

    def test_same_title_different_order_matches_without_sku(self):
        left = product("mytek", "Imprimante Laser HP 107A Noir", None, "HP", "IMPRESSION")
        right = product("tunisianet", "HP 107A Imprimante Laser Noir", None, "hp", "Impression")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "match")
        self.assertEqual(result.method, "exact_title")
        self.assertGreaterEqual(result.confidence, 0.92)

    def test_conflicting_model_same_brand_rejects(self):
        left = product("mytek", "PC Portable HP Victus 15-fa1006nk 8Go", None, "HP")
        right = product("tunisianet", "PC Portable HP Victus 15-fb3008nk 8Go", None, "HP")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("model_conflict", result.conflicts)

    def test_short_phone_model_conflict_rejects(self):
        left = product("mytek", "Smartphone Samsung Galaxy S25 5G 12Go 256Go Bleu", None, "Samsung")
        right = product("spacenet", "Samsung Galaxy S26 5G 12Go 256Go Bleu", None, "Samsung")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("model_conflict", result.conflicts)

    def test_network_5g_is_not_extracted_as_ram(self):
        attrs = extract_attributes("Smartphone Samsung Galaxy S26 5G 12Go 512Go Noir")

        self.assertEqual(attrs["ram_gb"], 12)
        self.assertEqual(attrs["storage_gb"], 512)

    def test_gpu_vram_is_not_extracted_as_system_ram(self):
        attrs = extract_attributes(
            "Pc Portable Gamer MSI Cyborg 15 B2RWFKG / Core 5 210H / RTX 5060 8G / 16 Go DDR5 / 512 Go SSD / Noir"
        )

        self.assertEqual(attrs["gpu"], "rtx5060")
        self.assertEqual(attrs["ram_gb"], 16)
        self.assertEqual(attrs["storage_gb"], 512)

    def test_phone_family_number_conflict_rejects(self):
        left = product("mytek", "Smartphone Honor 400 Lite 5G 8Go 256Go Gris", None, "Honor")
        right = product("spacenet", "Smartphone Honor 600 Lite 5G 8Go 256Go Gris", None, "Honor")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("model_conflict", result.conflicts)

    def test_phone_tier_conflict_rejects(self):
        left = product("mytek", "Smartphone Samsung Galaxy S26 5G 12Go 512Go Noir", None, "Samsung")
        right = product("spacenet", "Samsung Galaxy S26 Ultra 5G 12Go 512Go Noir", None, "Samsung")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("tier_conflict", result.conflicts)

    def test_same_sku_with_ram_variant_goes_to_review(self):
        left = product(
            "spacenet",
            "PC Portable MSI Cyborg 17 B2RWEKG-084XFR i7 RTX 5060 8Go 512Go",
            "B2RWEKG-084XFR",
            "MSI",
        )
        right = product(
            "tunisianet",
            "PC Portable MSI Cyborg 17 B2RWEKG-084XFR i7 RTX 5060 16Go 512Go",
            "B2RWEKG-084XFR",
            "MSI",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "review")
        self.assertIn("ram_gb_conflict", result.conflicts)

    def test_gpu_variant_conflict_rejects(self):
        left = product(
            "spacenet",
            "PC Portable MSI Cyborg 17 B2RWEKG i7 RTX 5050 16Go 512Go",
            None,
            "MSI",
        )
        right = product(
            "tunisianet",
            "PC Portable MSI Cyborg 17 B2RWEKG i7 RTX 5060 16Go 512Go",
            None,
            "MSI",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("gpu_conflict", result.conflicts)

    def test_graphics_card_board_variant_conflict_rejects(self):
        left = product(
            "mytek",
            "Carte Graphique MSI GeForce RTX 5060 8G VENTUS 2X OC",
            None,
            "MSI",
            "Composants",
        )
        right = product(
            "spacenet",
            "Carte Graphique Gaming MSI GeForce RTX 5060 8Go GDDR7 Shadow 2X OC Bulk",
            None,
            "MSI",
            "Composants",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("gpu_board_conflict", result.conflicts)

    def test_gpu_ti_variant_conflict_rejects(self):
        left = product(
            "mytek",
            "Carte Graphique ZOTAC Gaming GeForce RTX 5060 8 Go AMP",
            None,
            "Zotac",
            "Composants",
        )
        right = product(
            "spacenet",
            "Carte Graphique Zotac Gaming GeForce RTX 5060 Ti 8Go GDDR7 Twin Edge",
            None,
            "Zotac",
            "Composants",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("gpu_conflict", result.conflicts)

    def test_zotac_board_variant_conflict_rejects(self):
        left = product(
            "mytek",
            "Carte Graphique ZOTAC Gaming GeForce RTX 5060 8 Go Solo",
            None,
            "Zotac",
            "Composants",
        )
        right = product(
            "spacenet",
            "Carte Graphique Gaming Zotac GeForce RTX 5060 Twin Edge 8Go GDDR7",
            None,
            "Zotac",
            "Composants",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("gpu_board_conflict", result.conflicts)

    def test_network_variant_conflict_rejects(self):
        left = product("mytek", "Smartphone Xiaomi Redmi Note 15 4G 8Go 256Go Noir", None, "Xiaomi")
        right = product("spacenet", "Smartphone Xiaomi Redmi Note 15 5G 8Go 256Go Noir", None, "Xiaomi")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("network_conflict", result.conflicts)

    def test_laptop_family_size_conflict_rejects(self):
        left = product("spacenet", "PC Portable MSI Cyborg 15 B2RWEKG i7 RTX 5060 16Go 512Go", None, "MSI")
        right = product("tunisianet", "PC Portable MSI Cyborg 17 B2RWEKG i7 RTX 5060 16Go 512Go", None, "MSI")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("model_conflict", result.conflicts)

    def test_color_variant_goes_to_review(self):
        left = product("mytek", "Smartphone Xiaomi Redmi Note 15 5G 8Go 256Go Noir", None, "Xiaomi")
        right = product("spacenet", "Smartphone Xiaomi Redmi Note 15 5G 8Go 256Go Bleu", None, "Xiaomi")

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "review")
        self.assertIn("color_conflict", result.conflicts)

    def test_accessory_size_variant_conflict_rejects(self):
        left = product(
            "mytek",
            "Tapis De Souris Gamer LENOVO IdeaPad M - Bleu foncé",
            None,
            "Lenovo",
            "Accessoires",
        )
        right = product(
            "spacenet",
            "Tapis Souris Gamer Lenovo IdeaPad Large Bleu Foncé",
            None,
            "Lenovo",
            "Accessoires",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "reject")
        self.assertIn("size_marker_conflict", result.conflicts)

    def test_exact_title_with_spec_variant_goes_to_review(self):
        left = product(
            "mytek",
            "Machine à Café CAFFITALY VOLTA S36 1450W + Paquet De 10 Capsules",
            None,
            "Caffitaly",
            "Electroménager",
            specifications={"Couleur": "Noir"},
        )
        right = product(
            "tunisianet",
            "Machine à Café CAFFITALY VOLTA S36 1450W + Paquet De 10 Capsules",
            None,
            "Caffitaly",
            "Electroménager",
            specifications={"Couleur": "Blanc"},
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "review")
        self.assertIn("color_conflict", result.conflicts)

    def test_bundle_variant_goes_to_review(self):
        left = product("mytek", "PC Portable HP Victus 15-fb3008nk Ryzen 5 8Go", "C65BFEA", "HP")
        right = product(
            "tunisianet",
            "PC Portable HP Victus 15-fb3008nk Ryzen 5 8Go Avec Souris Gaming Offerte",
            "BUC65BFEA",
            "HP",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "review")
        self.assertIn("bundle_marker", result.conflicts)

    def test_missing_sku_can_match_by_title_and_specs(self):
        left = product(
            "mytek",
            "Pc Portable Dell Pro 16 Intel Core 5 120U 8Go 512Go SSD Gris",
            None,
            "Dell",
            specifications={"Mémoire": "8 Go", "Disque Dur": "512 Go SSD"},
        )
        right = product(
            "spacenet",
            "Dell Pro 16 Core 5 120U 512 Go SSD 8 Go Gris",
            None,
            "DELL",
            specifications={"Mémoire": "8Go", "Type Disque Dur": "512Go SSD"},
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "match")
        self.assertIn(result.method, {"rules", "exact_title"})

    def test_different_present_skus_with_fuzzy_match_go_to_review(self):
        left = product(
            "mytek",
            "PC Portable LENOVO IdeaPad 1 15IJL7 Intel Celeron N4500 8Go 256Go SSD - Gris",
            "82LX00CFFG",
            "Lenovo",
        )
        right = product(
            "tunisianet",
            "Pc Portable Lenovo IdeaPad 1 15IJL7 Celeron N4500 8 Go 256 Go SSD Gris",
            "82LX00GYFG-2Y",
            "Lenovo",
        )

        result = score_pair(left, right, category_compatible=True)

        self.assertEqual(result.decision, "review")
        self.assertIn("sku_mismatch", result.conflicts)


class ClusterTests(unittest.TestCase):
    def test_build_clusters_keeps_same_shop_duplicates(self):
        products = [
            product("mytek", "PC Portable Lenovo A", "SKU-1", "Lenovo"),
            product("mytek", "PC Portable Lenovo A Duplicate", "SKU-1", "Lenovo"),
            product("spacenet", "Pc Portable Lenovo A", "SKU-1", "Lenovo"),
        ]
        edges = [
            {"left_id": "mytek:0", "right_id": "spacenet:2", "confidence": 0.99, "method": "sku"},
            {"left_id": "mytek:1", "right_id": "spacenet:2", "confidence": 0.99, "method": "sku"},
        ]

        clusters = build_clusters(
            {"mytek:0": products[0], "mytek:1": products[1], "spacenet:2": products[2]},
            edges,
        )

        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0]["members"]["mytek"]), 2)
        self.assertEqual(len(clusters[0]["members"]["spacenet"]), 1)


class MatcherIntegrationTests(unittest.TestCase):
    def test_loader_deduplicates_products_by_url(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            duplicate = product("mytek", "PC Portable Lenovo A", "SKU-1", "Lenovo")
            duplicate["url"] = "https://example.test/product-a"
            duplicate_again = dict(duplicate)
            duplicate_again["price"] = 999
            unique = product("mytek", "PC Portable Lenovo B", "SKU-2", "Lenovo")
            unique["url"] = "https://example.test/product-b"
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps([duplicate, duplicate_again, unique]),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text("[]", encoding="utf-8")
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")

            loaded = load_products(root)

            self.assertEqual(len(loaded["mytek"]), 2)
            self.assertEqual(loaded["mytek"][0]["price"], 1000)

    def test_matcher_routes_uncertain_candidates_to_review(self):
        matcher = ProductMatcher(
            category_groups=[
                {
                    "canonical": "Informatique",
                    "mytek": ["INFORMATIQUE"],
                    "spacenet": ["Informatique"],
                    "tunisianet": ["Informatique"],
                }
            ],
            auto_threshold=0.92,
            review_threshold=0.75,
        )
        products = {
            "mytek": [
                product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go Gris", "82LX00H3FG", "Lenovo", "INFORMATIQUE")
            ],
            "spacenet": [
                product("spacenet", "Pc Portable Lenovo IdeaPad 1 8Go 256Go", "82LX00H3FG", "Lenovo", "Informatique"),
                product("spacenet", "Pc Portable Lenovo IdeaPad 1 8Go 512Go", None, "Lenovo", "Informatique"),
            ],
            "tunisianet": [],
        }

        result = matcher.match(products)

        self.assertEqual(len(result["clusters"]), 1)
        self.assertEqual(len(result["manual_review"]), 1)
        self.assertEqual(result["manual_review"][0]["decision"], "review")

    def test_runner_writes_expected_output_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            (root / "top_category_matches.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "canonical": "Informatique",
                                "mytek": ["INFORMATIQUE"],
                                "spacenet": ["Informatique"],
                                "tunisianet": ["Informatique"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product(
                            "mytek",
                            "PC Portable Lenovo IdeaPad 1 8Go 256Go",
                            "82LX00H3FG",
                            "Lenovo",
                            "INFORMATIQUE",
                        )
                    ]
                ),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product(
                            "spacenet",
                            "Pc Portable Lenovo IdeaPad 1 8 Go 256 Go",
                            "82LX-00H3-FG",
                            "Lenovo",
                            "Informatique",
                        )
                    ]
                ),
                encoding="utf-8",
            )
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")

            summary = run_matcher(root)

            self.assertEqual(summary["clusters"], 1)
            self.assertTrue((root / "product_clusters.json").exists())
            self.assertTrue((root / "manual_review_queue.json").exists())
            self.assertTrue((root / "match_run_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
