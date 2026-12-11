# Recipe HTML importer

The search index remains unchanged. The importer is a separate, review-gated
workflow for turning schema.org recipe pages into Cookage database records.

## Extract

Use local cached HTML when available:

```console
python recipe_importer.py extract "websites\www.bbcgoodfood.com" --output import-candidates
```

Or fetch a permitted live URL. Live domains must be explicitly allowed and
`robots.txt` is checked:

```console
python recipe_importer.py extract https://www.bbcgoodfood.com/recipes/... --output import-candidates
```

Each candidate contains the source URL, raw ingredient text, parsed fields,
steps, inferred actions, image URLs, confidence warnings and rights flags. An
`extraction-report.json` summarizes field coverage. Pages without Recipe JSON-LD
are skipped.

## Review and approve

Edit the generated candidate, resolve warnings and confirm that the relevant
site's terms permit the requested copying:

```console
python recipe_importer.py approve import-candidates\recipe.json --by "Arun" --copy-text
```

Add `--copy-images` only when image bytes may also be copied. The backend
rejects candidates which are not approved or do not have text-copy permission.

## Import

Configure the same secret in the Portfolio backend and importer:

```console
set RECIPE_IMPORT_TOKEN=a-long-random-secret
python recipe_importer.py import import-candidates\recipe.json --api-url http://localhost:3000 --token %RECIPE_IMPORT_TOKEN%
```

Use `--dry-run` to validate and count an approved candidate without sending it.
Imports are idempotent by normalized source URL. The Nest importer transaction
replaces the recipe's imported ingredients, steps and images atomically.

## Reliability

Titles, descriptions, source image URLs, ingredient lists and Recipe JSON-LD
instruction arrays are generally reliable when present. Recipe authors and
source URLs are less consistent. Quantities parsed from free text, inferred
actions and ingredient-to-step associations require human review. The importer
preserves raw ingredient text rather than converting uncertain strings into
invented quantities or units.
