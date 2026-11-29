"""Generate a validated HardcodedOntology module from a text skeleton.

Supported skeleton lines:

    ClassName < ParentName -- Label -- Description -- aliases=a|b
    RootClass -- Label -- Description
    relationName: DomainA, DomainB -> RangeA -- Label -- Description
    sameAs: Entity -> Entity -- Same as -- Identity relation -- symmetric

Unknown parent classes become roots. Relation domain/range entries outside the
class set are removed; a relation is skipped when either side becomes empty.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClassSpec:
    name: str
    parent: str | None
    label: str
    description: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class RelationSpec:
    name: str
    domains: tuple[str, ...]
    ranges: tuple[str, ...]
    label: str
    description: str
    aliases: tuple[str, ...]
    symmetric: bool


def snake_case(value: str) -> str:
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value.strip())
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    value = re.sub(r"[^A-Za-z0-9]+", "_", value)
    return value.strip("_").lower()


def human_label(value: str) -> str:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    spaced = re.sub(r"[_-]+", " ", spaced)
    return " ".join(part.capitalize() for part in spaced.split())


def _metadata(value: str | None) -> tuple[tuple[str, ...], bool]:
    aliases: tuple[str, ...] = ()
    symmetric = False
    for item in (value or "").split(";"):
        item = item.strip()
        if not item:
            continue
        if item == "symmetric":
            symmetric = True
        elif item.startswith("aliases="):
            aliases = tuple(
                alias.strip()
                for alias in item.removeprefix("aliases=").split("|")
                if alias.strip()
            )
        else:
            raise ValueError(f"Unknown skeleton metadata: {item!r}")
    return aliases, symmetric


def _parts(line: str) -> tuple[str, str | None, str | None, str | None]:
    values = [part.strip() for part in line.split(" -- ", maxsplit=3)]
    values.extend([None] * (4 - len(values)))
    return values[0], values[1], values[2], values[3]


def parse_skeleton(path: Path) -> tuple[list[ClassSpec], list[RelationSpec]]:
    section = ""
    classes: list[ClassSpec] = []
    relations: list[RelationSpec] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("# ") or line.startswith("<!--"):
            continue
        if line.startswith("##"):
            heading = line.casefold()
            if "klasse" in heading:
                section = "classes"
            elif "propert" in heading or "relation" in heading:
                section = "relations"
            else:
                section = ""
            continue
        try:
            if section == "classes":
                left, label, description, metadata = _parts(line)
                if " < " in left:
                    name, parent = (part.strip() for part in left.split(" < ", 1))
                else:
                    name, parent = left.strip(), None
                aliases, symmetric = _metadata(metadata)
                if symmetric:
                    raise ValueError("Class metadata cannot be symmetric")
                classes.append(
                    ClassSpec(
                        name=name,
                        parent=parent,
                        label=label or human_label(name),
                        description=description
                        or f"Klasse `{name}` des generierten Ontologieprofils.",
                        aliases=aliases,
                    )
                )
            elif section == "relations":
                left, label, description, metadata = _parts(line)
                name, signature = (part.strip() for part in left.split(":", 1))
                domains_raw, ranges_raw = (
                    part.strip() for part in signature.split(" -> ", 1)
                )
                aliases, symmetric = _metadata(metadata)
                relations.append(
                    RelationSpec(
                        name=name,
                        domains=tuple(
                            value.strip()
                            for value in domains_raw.split(",")
                            if value.strip()
                        ),
                        ranges=tuple(
                            value.strip()
                            for value in ranges_raw.split(",")
                            if value.strip()
                        ),
                        label=label or human_label(name),
                        description=description
                        or f"Relation `{name}` des generierten Ontologieprofils.",
                        aliases=aliases,
                        symmetric=symmetric,
                    )
                )
            else:
                raise ValueError("Line is outside a supported section")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not classes:
        raise ValueError(f"No classes found in {path}")
    if not relations:
        raise ValueError(f"No relations found in {path}")
    return classes, relations


def _tuple(values: tuple[str, ...]) -> str:
    if len(values) == 1:
        return f"({values[0]!r},)"
    return repr(values)


def render_module(
    *,
    source: Path,
    ontology_name: str,
    version: str,
    constant_prefix: str,
    class_fallback: str,
    relation_fallback: str,
) -> tuple[str, int, int, int]:
    classes, relations = parse_skeleton(source)
    class_names = {item.name for item in classes}
    if len(class_names) != len(classes):
        raise ValueError("Duplicate class names in skeleton")
    relation_names = {item.name for item in relations}
    if len(relation_names) != len(relations):
        raise ValueError("Duplicate relation names in skeleton")

    skipped = 0
    rendered_relations: list[tuple[RelationSpec, tuple[str, ...], tuple[str, ...]]] = []
    for item in relations:
        domains = tuple(snake_case(value) for value in item.domains if value in class_names)
        ranges = tuple(snake_case(value) for value in item.ranges if value in class_names)
        if not domains or not ranges:
            skipped += 1
            continue
        rendered_relations.append((item, domains, ranges))

    prefix = re.sub(r"[^A-Za-z0-9]+", "_", constant_prefix).strip("_").upper()
    class_constant = f"{prefix}_CLASSES"
    relation_constant = f"{prefix}_RELATIONS"
    ontology_constant = f"{prefix}_ONTOLOGY"
    lines = [
        f'"""Hardcoded ontology generated from `{source.name}`.',
        "",
        "Do not edit this module manually; update the skeleton and run",
        "`mach/_generate_ontology.py` again.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from Indexing_onthologie.ontology import (",
        "    HardcodedOntology,",
        "    OntologyClass,",
        "    OntologyRelation,",
        ")",
        "",
        "",
        f"{class_constant} = (",
    ]
    for item in classes:
        parent = snake_case(item.parent) if item.parent in class_names else None
        lines.append(
            "    OntologyClass("
            f"{snake_case(item.name)!r}, {item.label!r}, {item.description!r}, "
            f"{parent!r}, {_tuple(item.aliases)}),"
        )
    lines.extend([")", "", "", f"{relation_constant} = ("])
    for item, domains, ranges in rendered_relations:
        lines.append(
            "    OntologyRelation("
            f"{snake_case(item.name)!r}, {item.label!r}, {item.description!r}, "
            f"{_tuple(domains)}, {_tuple(ranges)}, {_tuple(item.aliases)}, "
            f"{item.symmetric!r}),"
        )
    lines.extend(
        [
            ")",
            "",
            "",
            f"{ontology_constant} = HardcodedOntology(",
            f"    name={ontology_name!r},",
            f"    version={version!r},",
            f"    classes={class_constant},",
            f"    relations={relation_constant},",
            f"    class_fallback={snake_case(class_fallback)!r},",
            f"    relation_fallback={snake_case(relation_fallback)!r},",
            ")",
            "",
        ]
    )
    return "\n".join(lines), len(classes), len(rendered_relations), skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--constant-prefix", required=True)
    parser.add_argument("--class-fallback", default="Entity")
    parser.add_argument("--relation-fallback", default="relatedTo")
    args = parser.parse_args()
    module, classes, relations, skipped = render_module(
        source=args.source,
        ontology_name=args.name,
        version=args.version,
        constant_prefix=args.constant_prefix,
        class_fallback=args.class_fallback,
        relation_fallback=args.relation_fallback,
    )
    args.output.write_text(module, encoding="utf-8")
    print(
        f"Generated {args.output}: classes={classes}, "
        f"relations={relations}, skipped_relations={skipped}"
    )


if __name__ == "__main__":
    main()
