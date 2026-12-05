"""Generate and evaluate the multilingual surface-parser benchmark."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import matplotlib
import pandas as pd

from .camera_ready import evaluate_surface, surface_tables
from .camera_ready_figures import draw_parser
from .io import write_csv
from .paths import DATA, PAPER_OUTPUTS


def surface_examples(config):
    labels = config["entity_labels"]
    entities = list(labels)
    templates = config["templates"]
    rows = []
    for index, entity in enumerate(entities):
        for lang, template in templates.items():
            subject = labels[entity].get(lang, labels[entity]["en"])
            for relation, opposite in (("capital", "currency"), ("currency", "capital")):
                canonical = template[relation].format(s=subject)
                paraphrase = template[f"para_{relation}"].format(s=subject)
                terms = "|".join(re.escape(term) for term in config["relation_terms"][relation])
                variants = {
                    "canonical": canonical,
                    "unseen_wording": paraphrase,
                    "unicode_spacing": "  " + unicodedata.normalize("NFKD", paraphrase) + "  \n",
                    "relation_token_deleted": re.sub(terms, "???", canonical, flags=re.I),
                    "entity_token_deleted": canonical.replace(subject, "???"),
                    "ambiguous_relations": canonical + " " + template[opposite].format(s=subject),
                }
                for condition, query in variants.items():
                    for parser in ("exact_template", "conservative_surface"):
                        rows.append({
                            "entity": entity, "lang": lang, "condition": condition, "parser": parser,
                            "query": query, "relation": relation,
                            "should_trigger": relation == "currency" and condition != "ambiguous_relations",
                        })
            other = labels[entities[(index + 1) % len(entities)]]
            rows.append({
                "entity": entity, "lang": lang, "condition": "outside_entity", "parser": "conservative_surface",
                "query": template["currency"].format(s=other.get(lang, other["en"])),
                "relation": "currency", "should_trigger": False,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "external" / "surface_parser_config.json")
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "tables")
    args = parser.parse_args()
    config = json.loads(args.dataset.read_text(encoding="utf-8"))
    examples = surface_examples(config)
    rows, stats = evaluate_surface(config, examples)
    write_csv(args.output / "surface_parser_inputs.csv", examples)
    for name, table in surface_tables(rows, stats).items():
        write_csv(args.output / f"{name}.csv", table)
    with matplotlib.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        draw_parser(stats, args.output)


if __name__ == "__main__":
    main()
