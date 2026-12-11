import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recipe_importer import approve_candidate, extract_candidate, import_candidate, parse_ingredient, save_candidate


class RecipeImporterTests(unittest.TestCase):
    def test_extracts_graph_recipe_and_canonical_fallback(self) -> None:
        html = """
        <link rel="canonical" href="https://example.test/recipes/soup">
        <script type="application/ld+json">
        {"@graph":[{
          "@type":"Recipe",
          "name":"Soup",
          "description":"A warm soup.",
          "author":{"@type":"Person","name":"A Cook"},
          "image":[{"@type":"ImageObject","url":"/images/soup.jpg"}],
          "recipeIngredient":["150 grams Basmati Rice","1-2 cups stock"],
          "recipeInstructions":[{"@type":"HowToSection","name":"Cook","itemListElement":[
            {"@type":"HowToStep","text":"Boil the stock."},
            {"@type":"HowToStep","text":"Stir in the rice."}
          ]}]
        }]}
        </script>
        """

        candidate = extract_candidate(html, "https://example.test/start")

        self.assertEqual(candidate.name, "Soup")
        self.assertEqual(candidate.sourceUrl, "https://example.test/recipes/soup")
        self.assertEqual(candidate.authorName, "A Cook")
        self.assertEqual(len(candidate.steps), 2)
        self.assertEqual(candidate.steps[0]["actions"][0]["name"], "boil")
        self.assertEqual(candidate.ingredients[0]["quantity"], 150)
        self.assertEqual(candidate.ingredients[0]["unit"], "grams")
        self.assertEqual(candidate.images[0]["url"], "https://example.test/images/soup.jpg")
        self.assertFalse(candidate.approved)

    def test_preserves_uncertain_ingredient_text(self) -> None:
        ingredient = parse_ingredient("salt and pepper, to taste")

        self.assertEqual(ingredient["rawText"], "salt and pepper, to taste")
        self.assertIsNone(ingredient["quantity"])
        self.assertTrue(ingredient["warnings"])

    def test_handles_mixed_and_unicode_fractions(self) -> None:
        self.assertEqual(parse_ingredient("1 1/2 cups stock")["quantity"], 1.5)
        self.assertEqual(parse_ingredient("½ tsp salt")["quantity"], 0.5)
        self.assertEqual(parse_ingredient("1½ cups stock")["quantity"], 1.5)

    def test_semantic_html_fills_incomplete_recipe_jsonld(self) -> None:
        candidate = extract_candidate(
            """
            <link rel="canonical" href="https://example.test/recipes/rice">
            <meta name="author" content="Site Cook">
            <main>
              <h1>Rice</h1>
              <div class="ingredients"><ul><li>100 grams rice</li></ul></div>
              <div class="method"><ol><li>Boil the rice.</li></ol></div>
            </main>
            <script type="application/ld+json">
            {"@type":"Recipe","name":"Rice","description":"Cooked rice."}
            </script>
            """
        )

        self.assertEqual(candidate.authorName, "Site Cook")
        self.assertEqual(candidate.ingredients[0]["unit"], "grams")
        self.assertEqual(candidate.steps[0]["actions"][0]["name"], "boil")

    def test_approval_is_required_for_dry_run_import(self) -> None:
        candidate = extract_candidate(
            """<link rel="canonical" href="https://example.test/r">
            <script type="application/ld+json">
            {"@type":"Recipe","name":"Soup","description":"Soup story",
            "author":"Cook","recipeIngredient":["salt, to taste"],
            "recipeInstructions":["Season."]}
            </script>"""
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = save_candidate(candidate, root)
            with self.assertRaisesRegex(ValueError, "not approved"):
                import_candidate(
                    path, "http://localhost", "secret", set(), root, dry_run=True
                )
            approve_candidate(path, "Reviewer", copy_text=True, copy_images=False)
            result = import_candidate(
                path, "http://localhost", "secret", set(), root, dry_run=True
            )
            self.assertTrue(result["dryRun"])


if __name__ == "__main__":
    unittest.main()
