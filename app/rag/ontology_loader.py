"""Načítanie OWL ontológie cez rdflib a tvorba čitateľných RAG záznamov.

Aplikácia neimplementuje plnohodnotný OWL DL reasoner. Využíva len explicitné
tvrdenia a bezpečné odvodenia, ktoré sú v ontológii priamo deklarované
(inverzné vlastnosti, symetria, hierarchia tried, intervaly pamäťových tried).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, OWL, URIRef, XSD
from rdflib.collection import Collection

SOURCE_NAME = "company_server.owl"


class OntologyLoadError(RuntimeError):
    """OWL súbor nie je možné bezpečne načítať alebo nemá očakávanú štruktúru."""


@dataclass(frozen=True)
class OntologyRecord:
    source_name: str
    entity_id: str
    record_type: str
    iri: str
    text: str


@dataclass(frozen=True)
class MemoryBand:
    class_name: str
    min_value: int | None
    min_inclusive: bool
    max_value: int | None
    max_inclusive: bool

    def contains(self, value: int) -> bool:
        if self.min_value is not None:
            if value < self.min_value:
                return False
            if value == self.min_value and not self.min_inclusive:
                return False
        if self.max_value is not None:
            if value > self.max_value:
                return False
            if value == self.max_value and not self.max_inclusive:
                return False
        return True

    def interval_text(self) -> str:
        left = ""
        if self.min_value is not None:
            left = f"{'>=' if self.min_inclusive else '>'} {self.min_value}"
        right = ""
        if self.max_value is not None:
            right = f"{'<=' if self.max_inclusive else '<'} {self.max_value}"
        if left and right:
            return f"{left} a {right}"
        if left:
            return left
        if right:
            return right
        return "bez obmedzenia"


def _local(value: URIRef | str | None) -> str:
    if value is None:
        return ""
    text = str(value)
    if "#" in text:
        text = text.rsplit("#", 1)[1]
    text = text.rstrip("/")
    if "/" in text:
        text = text.rsplit("/", 1)[1]
    return text


def _display_type(value: URIRef | str | None) -> str:
    if value is None:
        return "?"
    text = str(value)
    prefixes = {
        str(RDFS): "rdfs",
        str(OWL): "owl",
        str(RDF): "rdf",
        str(XSD): "xsd",
    }
    for base, prefix in prefixes.items():
        if text.startswith(base):
            return f"{prefix}:{_local(text)}"
    return _local(text)


def _label(graph: Graph, subject: URIRef | BNode) -> str:
    value = graph.value(subject, RDFS.label)
    if value is not None:
        return str(value)
    return _local(subject) if isinstance(subject, URIRef) else str(subject)


def _list(graph: Graph, node: object) -> list[object]:
    if node is None:
        return []
    try:
        return list(Collection(graph, node))
    except Exception:
        return []


def _first_literal(graph: Graph, subject: object, predicate: URIRef) -> str | None:
    value = graph.value(subject, predicate)
    return str(value) if value is not None else None


def _datatype_interval(graph: Graph, datatype_node: object) -> str:
    """Zobrazí obmedzený dátový typ, napr. integer [>= 8, < 16]."""
    base = graph.value(datatype_node, OWL.onDatatype)
    base_name = _display_type(base)
    facets: list[str] = []
    restrictions_node = graph.value(datatype_node, OWL.withRestrictions)
    for facet_node in _list(graph, restrictions_node):
        for predicate, value in graph.predicate_objects(facet_node):
            local = _local(predicate)
            if local in {
                "minInclusive",
                "maxInclusive",
                "minExclusive",
                "maxExclusive",
            }:
                symbol = {
                    "minInclusive": ">=",
                    "maxInclusive": "<=",
                    "minExclusive": ">",
                    "maxExclusive": "<",
                }[local]
                facets.append(f"{symbol} {value}")
    if facets:
        return f"{base_name} [{', '.join(facets)}]"
    return base_name


def render_class_expression(graph: Graph, node: object) -> str:
    """Preloží jednoduchý class expression do čitateľného textu."""
    if isinstance(node, URIRef):
        return _local(node)
    if not isinstance(node, BNode):
        return str(node)

    if (node, RDF.type, OWL.Restriction) in graph or graph.value(node, OWL.onProperty):
        prop = graph.value(node, OWL.onProperty)
        prop_name = _local(prop)
        some = graph.value(node, OWL.someValuesFrom)
        only = graph.value(node, OWL.allValuesFrom)
        has_value = graph.value(node, OWL.hasValue)
        if some is not None:
            if isinstance(some, BNode) and graph.value(some, OWL.onDatatype) is not None:
                return f"{prop_name} some {_datatype_interval(graph, some)}"
            return f"{prop_name} some {_local(some) if isinstance(some, URIRef) else render_class_expression(graph, some)}"
        if only is not None:
            return f"{prop_name} only {_local(only) if isinstance(only, URIRef) else render_class_expression(graph, only)}"
        if has_value is not None:
            if isinstance(has_value, Literal):
                return f'{prop_name} value "{has_value}"'
            return f"{prop_name} value {_local(has_value)}"
        return f"obmedzenie na {prop_name}"

    intersection = graph.value(node, OWL.intersectionOf)
    if intersection is not None:
        parts = [render_class_expression(graph, item) for item in _list(graph, intersection)]
        return " a ".join(parts)

    union = graph.value(node, OWL.unionOf)
    if union is not None:
        parts = [render_class_expression(graph, item) for item in _list(graph, union)]
        return " alebo ".join(parts)

    return _local(node) if isinstance(node, URIRef) else "anonymná trieda"


def _parse_facets(graph: Graph, datatype_node: object) -> dict[str, object]:
    result: dict[str, object] = {}
    base = graph.value(datatype_node, OWL.onDatatype)
    result["base"] = base
    restrictions_node = graph.value(datatype_node, OWL.withRestrictions)
    for facet_node in _list(graph, restrictions_node):
        for predicate, value in graph.predicate_objects(facet_node):
            local = _local(predicate)
            if local in {
                "minInclusive",
                "maxInclusive",
                "minExclusive",
                "maxExclusive",
            }:
                try:
                    result[local] = int(value)
                except (TypeError, ValueError):
                    pass
    return result


def _find_memory_band_nodes(
    graph: Graph, classes: Iterable[URIRef], memory_property: URIRef
) -> list[MemoryBand]:
    bands: list[MemoryBand] = []
    for class_iri in classes:
        for equivalent in graph.objects(class_iri, OWL.equivalentClass):
            if not isinstance(equivalent, BNode):
                continue
            intersection = graph.value(equivalent, OWL.intersectionOf)
            items = _list(graph, intersection) if intersection is not None else [equivalent]
            for item in items:
                if not isinstance(item, BNode):
                    continue
                prop = graph.value(item, OWL.onProperty)
                if prop != memory_property:
                    continue
                datatype_node = graph.value(item, OWL.someValuesFrom)
                if datatype_node is None:
                    continue
                facets = _parse_facets(graph, datatype_node)
                min_value = None
                max_value = None
                min_inclusive = True
                max_inclusive = False
                if "minInclusive" in facets:
                    min_value = int(facets["minInclusive"])  # type: ignore[arg-type]
                    min_inclusive = True
                elif "minExclusive" in facets:
                    min_value = int(facets["minExclusive"])  # type: ignore[arg-type]
                    min_inclusive = False
                if "maxInclusive" in facets:
                    max_value = int(facets["maxInclusive"])  # type: ignore[arg-type]
                    max_inclusive = True
                elif "maxExclusive" in facets:
                    max_value = int(facets["maxExclusive"])  # type: ignore[arg-type]
                    max_inclusive = False
                if min_value is None and max_value is None:
                    continue
                bands.append(
                    MemoryBand(
                        class_name=_local(class_iri),
                        min_value=min_value,
                        min_inclusive=min_inclusive,
                        max_value=max_value,
                        max_inclusive=max_inclusive,
                    )
                )
    # Deduplikácia (rovnaká trieda môže mať teoreticky viac ekvivalentných ciest).
    unique: dict[str, MemoryBand] = {}
    for band in bands:
        unique[band.class_name] = band
    return sorted(
        unique.values(),
        key=lambda band: (
            band.min_value if band.min_value is not None else -10**9,
            band.max_value if band.max_value is not None else 10**9,
        ),
    )


@dataclass
class OntologyKnowledge:
    """Rýchlo použiteľné fakty z ontológie pre vyhľadávanie a UI."""

    path: Path
    ontology_iri: str
    graph: Graph
    iri_by_local: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    individual_names: list[str] = field(default_factory=list)
    property_names: list[str] = field(default_factory=list)
    object_properties: dict[str, dict] = field(default_factory=dict)
    data_properties: dict[str, dict] = field(default_factory=dict)
    direct_superclasses: dict[str, list[str]] = field(default_factory=dict)
    all_superclasses: dict[str, list[str]] = field(default_factory=dict)
    types: dict[str, list[str]] = field(default_factory=dict)
    server_names: list[str] = field(default_factory=list)
    department_names: list[str] = field(default_factory=list)
    service_names: list[str] = field(default_factory=list)
    server_memory: dict[str, int] = field(default_factory=dict)
    server_location: dict[str, str] = field(default_factory=dict)
    server_managers: dict[str, list[str]] = field(default_factory=dict)
    server_services: dict[str, list[str]] = field(default_factory=dict)
    server_backup: dict[str, list[str]] = field(default_factory=dict)
    server_connected: dict[str, list[str]] = field(default_factory=dict)
    department_servers: dict[str, list[str]] = field(default_factory=dict)
    department_supports: dict[str, list[str]] = field(default_factory=dict)
    service_hosts: dict[str, list[str]] = field(default_factory=dict)
    service_depends: dict[str, list[str]] = field(default_factory=dict)
    service_supported_by: dict[str, list[str]] = field(default_factory=dict)
    memory_bands: list[MemoryBand] = field(default_factory=list)
    disjoint_groups: list[list[str]] = field(default_factory=list)
    direct_disjoint: list[tuple[str, str]] = field(default_factory=list)
    all_different: list[str] = field(default_factory=list)
    location_values: list[str] = field(default_factory=list)
    restriction_count: int = 0
    records_by_entity: dict[str, str] = field(default_factory=dict)
    records_by_id: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    # -- pomocné metódy -------------------------------------------------

    def memory_band_for(self, value: int) -> MemoryBand | None:
        for band in self.memory_bands:
            if band.contains(value):
                return band
        return None

    def is_type_of(self, type_name: str, ancestor: str) -> bool:
        return type_name == ancestor or ancestor in self.all_superclasses.get(type_name, [])

    def entity_kind(self, name: str) -> str:
        if name in self.server_names:
            return "server"
        if name in self.department_names:
            return "oddelenie"
        if name in self.service_names:
            return "služba"
        if name in self.individual_names:
            return "inštancia"
        return "entita"

    def primary_type(self, name: str) -> str:
        types = self.types.get(name, [])
        return types[0] if types else "?"

    def server_line(self, name: str) -> str:
        parts = [f"{name} ({self.primary_type(name)})"]
        if name in self.server_memory:
            parts.append(f"memoryGB={self.server_memory[name]}")
            band = self.memory_band_for(self.server_memory[name])
            if band:
                parts.append(f"pamäťová kategória={band.class_name}")
        if name in self.server_location:
            parts.append(f"location={self.server_location[name]}")
        if self.server_managers.get(name):
            parts.append("správca=" + ", ".join(self.server_managers[name]))
        if self.server_services.get(name):
            parts.append("hostuje=" + ", ".join(self.server_services[name]))
        if self.server_backup.get(name):
            parts.append("záložný server=" + ", ".join(self.server_backup[name]))
        if self.server_connected.get(name):
            parts.append("connectedTo=" + ", ".join(self.server_connected[name]))
        return "; ".join(parts)

    def department_line(self, name: str) -> str:
        parts = [f"{name} ({self.primary_type(name)})"]
        if self.department_servers.get(name):
            parts.append("spravuje=" + ", ".join(self.department_servers[name]))
        if self.department_supports.get(name):
            parts.append("podporuje=" + ", ".join(self.department_supports[name]))
        return "; ".join(parts)

    def service_line(self, name: str) -> str:
        parts = [f"{name} ({self.primary_type(name)})"]
        if self.service_hosts.get(name):
            parts.append("hostujú=" + ", ".join(self.service_hosts[name]))
        if self.service_depends.get(name):
            parts.append("dependsOn=" + ", ".join(self.service_depends[name]))
        if self.service_supported_by.get(name):
            parts.append("podporuje oddelenie=" + ", ".join(self.service_supported_by[name]))
        return "; ".join(parts)

    def focus_description(self, name: str) -> str:
        if name in self.server_names:
            base = self.server_line(name)
            derived_managers = self.server_managers.get(name, [])
            extras: list[str] = []
            if derived_managers:
                extras.append(
                    "inverzne: "
                    + ", ".join(f"{dept} manages {name}" for dept in derived_managers)
                )
            if self.server_backup.get(name):
                extras.append(
                    "inverzne: "
                    + ", ".join(f"{backup} backsUp {name}" for backup in self.server_backup[name])
                )
            for service in self.server_services.get(name, []):
                extras.append(f"inverzne: {service} hostedOn {name}")
            if extras:
                base += ". " + "; ".join(extras)
            return base
        if name in self.department_names:
            return self.department_line(name)
        if name in self.service_names:
            return self.service_line(name)
        return f"{name} je inštancia triedy {self.primary_type(name)}."

    def summary_hint(self, summary_id: str) -> str:
        text = self.records_by_entity.get(summary_id, "")
        lines = text.splitlines()
        # Vynechaj technickú hlavičku (Zdroj, Typ záznamu, Entita, IRI).
        if lines and lines[0].startswith("Zdroj:"):
            lines = lines[4:]
        return "\n".join(lines).strip()

    def extract_entity_mentions(self, text: str) -> list[str]:
        """Nájde pomenované inštancie v texte (server, oddelenie, služba)."""
        matches: list[tuple[int, str]] = []
        for name in sorted(self.individual_names, key=len, reverse=True):
            pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                matches.append((match.start(), name))
        # Deduplikácia podľa pozície/názvu.
        seen: set[tuple[int, str]] = set()
        ordered: list[str] = []
        for position, name in sorted(matches):
            key = (position, name)
            if key in seen:
                continue
            seen.add(key)
            if name not in ordered:
                ordered.append(name)
        return ordered

    def contains_known_term(self, text: str) -> bool:
        terms = set(self.individual_names) | set(self.class_names) | set(self.property_names)
        terms |= set(self.location_values)
        lowered = text.casefold()
        for term in terms:
            pattern = r"(?<![A-Za-z0-9_])" + re.escape(term.casefold()) + r"(?![A-Za-z0-9_])"
            if re.search(pattern, lowered):
                return True
        return False


def _ancestors(graph: Graph, class_iri: URIRef, seen: set[URIRef] | None = None) -> list[URIRef]:
    if seen is None:
        seen = set()
    result: list[URIRef] = []
    for parent in graph.objects(class_iri, RDFS.subClassOf):
        if not isinstance(parent, URIRef) or parent in seen:
            continue
        seen.add(parent)
        result.append(parent)
        result.extend(_ancestors(graph, parent, seen))
    return result


def _property_record(knowledge: OntologyKnowledge, name: str) -> str:
    info = knowledge.object_properties.get(name) or knowledge.data_properties.get(name)
    if info is None:
        return ""
    iri = info["iri"]
    kind = info["kind"]
    lines = [
        f"Zdroj: {SOURCE_NAME}",
        f"Typ záznamu: vlastnosť",
        f"Entita: {name}",
        f"IRI: {iri}",
        "",
        f"Vlastnosť {name} je {kind} vlastnosť.",
        f"Doména: {', '.join(info['domain']) or 'neuvedená'}.",
        f"Rozsah: {', '.join(info['range']) or 'neuvedený'}.",
    ]
    if info.get("inverse"):
        lines.append(f"Inverzná vlastnosť: {info['inverse']}.")
    characteristics = info.get("characteristics", [])
    if characteristics:
        lines.append("Deklarované charakteristiky: " + ", ".join(characteristics) + ".")
    else:
        lines.append(
            "Deklarované charakteristiky: žiadna funkčná, symetrická ani tranzitívna "
            "charakteristika nie je v OWL explicitne uvedená."
        )
    if info.get("transitive"):
        lines.append("Vlastnosť je deklarovaná ako tranzitívna.")
    else:
        lines.append("Tranzitivita nie je deklarovaná.")
    if name == "connectedTo":
        lines.append(
            "Vlastnosť connectedTo je symetrická; z connectedTo A B vyplýva connectedTo B A. "
            "Tranzitivita connectedTo nie je deklarovaná."
        )
    if name == "dependsOn":
        lines.append(
            "Vlastnosť dependsOn nemá deklarovanú tranzitivitu, asymetriu ani ireflexivitu. "
            "Z dependsOn A B a dependsOn B C preto nemožno bez ďalšej axiómy automaticky "
            "odvodiť dependsOn A C."
        )
    examples = info.get("examples", [])
    if examples:
        lines.append("Príklady explicitných tvrdení: " + "; ".join(examples) + ".")
    comment = info.get("comment")
    if comment:
        lines.append(f"Poznámka: {comment}")
    return "\n".join(lines)


def _class_record(knowledge: OntologyKnowledge, name: str) -> str:
    iri = knowledge.iri_by_local.get(name, "")
    graph = knowledge.graph
    cls_iri = URIRef(iri)
    lines = [
        f"Zdroj: {SOURCE_NAME}",
        "Typ záznamu: trieda",
        f"Entita: {name}",
        f"IRI: {iri}",
        "",
        f"Trieda {name}.",
    ]
    direct_parents = knowledge.direct_superclasses.get(name, [])
    if direct_parents:
        lines.append("Priama pomenovaná nadtrieda: " + ", ".join(direct_parents) + ".")
    else:
        lines.append("Nemá explicitnú pomenovanú nadtriedu.")
    all_parents = knowledge.all_superclasses.get(name, [])
    if all_parents:
        lines.append("Všetky pomenované nadtriedy: " + ", ".join(all_parents) + ".")

    restrictions: list[str] = []
    for child in graph.objects(cls_iri, RDFS.subClassOf):
        if isinstance(child, BNode) and graph.value(child, OWL.onProperty) is not None:
            restrictions.append(render_class_expression(graph, child))
    if restrictions:
        lines.append("Priame obmedzenia:")
        lines.extend(f"- {item}" for item in restrictions)

    equivalents: list[str] = []
    for child in graph.objects(cls_iri, OWL.equivalentClass):
        equivalents.append(render_class_expression(graph, child))
    if equivalents:
        lines.append("Ekvivalentná definícia: " + " | ".join(equivalents))

    disjoint_with = sorted(
        _local(target) for target in graph.objects(cls_iri, OWL.disjointWith) if isinstance(target, URIRef)
    )
    if disjoint_with:
        lines.append("Disjunktná s triedou: " + ", ".join(disjoint_with) + ".")
    for group in knowledge.disjoint_groups:
        if name in group:
            lines.append(
                "Je v skupine vzájomne disjunktných tried: " + ", ".join(group) + "."
            )

    comment = _first_literal(graph, cls_iri, RDFS.comment)
    if comment:
        lines.append(f"Poznámka: {comment}")
    return "\n".join(lines)


def _constraint_record(
    knowledge: OntologyKnowledge, class_name: str, index: int, restriction: BNode
) -> OntologyRecord:
    class_iri = knowledge.iri_by_local.get(class_name, "")
    rendered = render_class_expression(knowledge.graph, restriction)
    text = "\n".join(
        [
            f"Zdroj: {SOURCE_NAME}",
            "Typ záznamu: obmedzenie",
            f"Entita: {class_name}__restriction_{index}",
            f"IRI: {restriction}",
            "",
            f"Obmedzenie triedy {class_name}:",
            f"- {rendered}.",
            f"Trieda {class_name} je podtriedou výrazu s týmto obmedzením.",
        ]
    )
    return OntologyRecord(
        source_name=SOURCE_NAME,
        entity_id=f"{class_name}__restriction_{index}",
        record_type="obmedzenie",
        iri=str(restriction),
        text=text,
    )


def _explicit_object_sentence(predicate: str, obj: str) -> str:
    mapping = {
        "managedBy": f"Je spravovaný oddelením {obj}.",
        "manages": f"Spravuje server {obj}.",
        "hosts": f"Hostuje službu {obj}.",
        "hostedOn": f"Je hostovaná na serveri {obj}.",
        "supports": f"Podporuje službu {obj}.",
        "supportedBy": f"Je podporovaná oddelením {obj}.",
        "usesBackupServer": f"Používa záložný server {obj}.",
        "backsUp": f"Zálohuje server {obj}.",
        "dependsOn": f"Závisí od služby {obj}.",
        "connectedTo": f"Je prepojený so serverom {obj}.",
    }
    return mapping.get(predicate, f"{predicate}: {obj}.")


def _explicit_data_sentence(predicate: str, value: str) -> str:
    if predicate == "memoryGB":
        return f"Hodnota memoryGB je {value}."
    if predicate == "location":
        return f"Lokalita je {value}."
    return f"{predicate} = {value}."


def _instance_record(knowledge: OntologyKnowledge, name: str) -> str:
    graph = knowledge.graph
    iri = knowledge.iri_by_local.get(name, "")
    entity_iri = URIRef(iri)
    types = knowledge.types.get(name, [])
    lines = [
        f"Zdroj: {SOURCE_NAME}",
        "Typ záznamu: inštancia",
        f"Entita: {name}",
        f"IRI: {iri}",
        "",
    ]
    if types:
        lines.append(f"{name} je inštancia triedy " + ", ".join(types) + ".")
        parents: list[str] = []
        for type_name in types:
            for parent in knowledge.all_superclasses.get(type_name, []):
                if parent not in parents and parent != "Server":
                    parents.append(parent)
        if "Server" in {
            ancestor
            for type_name in types
            for ancestor in [type_name, *knowledge.all_superclasses.get(type_name, [])]
        }:
            parents.append("Server")
        if parents:
            lines.append("Nadtriedy: " + ", ".join(dict.fromkeys(parents)) + ".")
    else:
        lines.append(f"{name} je pomenovaná inštancia.")

    explicit_obj: list[str] = []
    explicit_data: list[str] = []
    for predicate, obj in graph.predicate_objects(entity_iri):
        if predicate in {RDF.type, RDFS.label, RDFS.comment}:
            continue
        pred_name = _local(predicate)
        if isinstance(obj, Literal):
            explicit_data.append(_explicit_data_sentence(pred_name, str(obj)))
        elif isinstance(obj, URIRef):
            explicit_obj.append(_explicit_object_sentence(pred_name, _local(obj)))
        elif isinstance(obj, BNode):
            explicit_obj.append(f"{pred_name}: {render_class_expression(graph, obj)}.")
    if explicit_obj:
        lines.append("Explicitné vzťahy:")
        lines.extend(f"- {item}" for item in explicit_obj)
    if explicit_data:
        lines.append("Explicitné dátové hodnoty:")
        lines.extend(f"- {item}" for item in explicit_data)

    # Inverzné a symetrické odvodenia.
    inverse_of: dict[str, str] = {}
    for prop_name, info in knowledge.object_properties.items():
        if info.get("inverse"):
            inverse_of[prop_name] = info["inverse"]

    derived: list[str] = []
    for predicate, obj in graph.predicate_objects(entity_iri):
        if predicate in {RDF.type, RDFS.label, RDFS.comment}:
            continue
        pred_name = _local(predicate)
        if not isinstance(obj, URIRef):
            continue
        if pred_name in inverse_of:
            derived.append(f"{_local(obj)} {inverse_of[pred_name]} {name}")
        if pred_name == "connectedTo":
            derived.append(f"{_local(obj)} connectedTo {name} (zo symetrie)")
    for subject, predicate in graph.subject_predicates(entity_iri):
        pred_name = _local(predicate)
        if pred_name in inverse_of:
            derived.append(f"{name} {inverse_of[pred_name]} {_local(subject)}")
        if pred_name == "connectedTo":
            derived.append(f"{name} connectedTo {_local(subject)} (zo symetrie)")

    if derived:
        # Deduplikácia a rozumný limit pre čitateľnosť.
        unique_derived = list(dict.fromkeys(derived))
        lines.append("Odvodené tvrdenia (z deklarovaných inverzií a symetrie):")
        lines.extend(f"- {item}." for item in unique_derived[:16])
        if len(unique_derived) > 16:
            lines.append(f"- ... a ďalšie ({len(unique_derived) - 16}).")

    value = knowledge.server_memory.get(name)
    if value is not None:
        band = knowledge.memory_band_for(value)
        if band:
            lines.append(
                f"Odvodená pamäťová trieda: {band.class_name} "
                f"(memoryGB {value} spĺňa interval {band.interval_text()})."
            )

    if name in knowledge.server_names:
        summary = knowledge.server_line(name)
        lines.append("Zhrnutie: " + summary + ".")
    elif name in knowledge.department_names:
        lines.append("Zhrnutie: " + knowledge.department_line(name) + ".")
    elif name in knowledge.service_names:
        lines.append("Zhrnutie: " + knowledge.service_line(name) + ".")

    return "\n".join(lines)


def _summary_records(knowledge: OntologyKnowledge) -> list[OntologyRecord]:
    records: list[OntologyRecord] = []

    def add(summary_id: str, title: str, lines: list[str]) -> None:
        text = "\n".join(
            [
                f"Zdroj: {SOURCE_NAME}",
                "Typ záznamu: definícia",
                f"Entita: {summary_id}",
                f"IRI: urn:rag:summary:{summary_id}",
                "",
                title,
                *lines,
            ]
        )
        iri = f"urn:rag:summary:{summary_id}"
        knowledge.records_by_entity[summary_id] = text
        knowledge.records_by_id[summary_id] = text
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=summary_id,
                record_type="definicia",
                iri=iri,
                text=text,
            )
        )

    # Prehľad serverov
    lines: list[str] = []
    for name in sorted(
        knowledge.server_names,
        key=lambda item: (knowledge.server_memory.get(item, 0), item),
    ):
        lines.append("- " + knowledge.server_line(name) + ".")
    add("summary_servers", "Prehľad všetkých pomenovaných serverov:", lines)

    # Najvyššia pamäť
    if knowledge.server_memory:
        max_value = max(knowledge.server_memory.values())
        top = sorted(
            name for name, value in knowledge.server_memory.items() if value == max_value
        )
        top_lines: list[str] = []
        for name in top:
            band = knowledge.memory_band_for(max_value)
            top_lines.append(
                f"- {name} má najvyššiu explicitnú hodnotu memoryGB = {max_value}"
                + (f"; pamäťová trieda {band.class_name}." if band else ".")
            )
        top_lines.append(
            f"- Maximum je odvodené z explicitných dátových vlastností memoryGB "
            f"spomedzi {len(knowledge.server_names)} serverov."
        )
        add("summary_highest_memory", "Najvyššia explicitná hodnota memoryGB:", top_lines)

    # Lokality
    location_groups: dict[str, list[str]] = defaultdict(list)
    for name, location in knowledge.server_location.items():
        location_groups[location].append(name)
    location_lines = [
        f"- {location}: {', '.join(sorted(servers))}."
        for location, servers in sorted(location_groups.items())
    ]
    add("summary_locations", "Servery podľa hodnoty location:", location_lines)

    # Správcovia
    manager_lines: list[str] = []
    for department in sorted(knowledge.department_names):
        servers = knowledge.department_servers.get(department, [])
        manager_lines.append(
            f"- {department} ({knowledge.primary_type(department)}) spravuje: "
            + (", ".join(servers) if servers else "žiadny explicitne zapísaný server")
            + "."
        )
    manager_lines.append(
        "- Vzťah managedBy má deklarovanú inverziu manages; z rack01 managedBy "
        "it_department sa odvodí it_department manages rack01."
    )
    add("summary_managers", "Správcovia serverov (managedBy):", manager_lines)

    # Služby
    service_lines: list[str] = []
    for service in sorted(knowledge.service_names):
        service_lines.append(
            f"- {service} ({knowledge.primary_type(service)}): hostujú "
            + (", ".join(knowledge.service_hosts.get(service, [])) or "žiadny server")
            + "; dependsOn "
            + (", ".join(knowledge.service_depends.get(service, [])) or "nič")
            + "."
        )
    add("summary_services", "Služby, ich hostujúce servery a závislosti:", service_lines)

    # Zálohovanie
    backup_users: dict[str, list[str]] = defaultdict(list)
    for server, backups in knowledge.server_backup.items():
        for backup in backups:
            backup_users[backup].append(server)
    backup_lines = [
        f"- {backup}: používajú ho servery "
        + (", ".join(sorted(users)) if users else "žiadne")
        + f" ({len(users)} explicitných vzťahov usesBackupServer)."
        for backup, users in sorted(backup_users.items())
    ]
    backup_lines.append(
        "- Vzťah usesBackupServer má inverziu backsUp; storage01 backsUp rack01 "
        "vyplýva z rack01 usesBackupServer storage01."
    )
    add("summary_backups", "Zálohovacie servery používané inými servermi:", backup_lines)

    # Pamäťové kategórie
    memory_lines = [
        f"- {band.class_name}: memoryGB {band.interval_text()}." for band in knowledge.memory_bands
    ]
    assignments: list[str] = []
    for name in sorted(
        knowledge.server_names,
        key=lambda item: (knowledge.server_memory.get(item, 0), item),
    ):
        value = knowledge.server_memory.get(name)
        if value is None:
            continue
        band = knowledge.memory_band_for(value)
        assignments.append(
            f"- {name}: {value} GB -> {band.class_name if band else 'neznáma kategória'}."
        )
    if assignments:
        memory_lines.append("Zaradenie konkrétnych serverov:")
        memory_lines.extend(assignments)
    add("summary_memory_categories", "Pamäťové kategórie a ich intervaly:", memory_lines)

    # Vlastnosti
    property_lines: list[str] = []
    for name, info in sorted(knowledge.object_properties.items()):
        characteristics = ", ".join(info.get("characteristics", [])) or "bez špeciálnej charakteristiky"
        property_lines.append(
            f"- {name}: doména {', '.join(info['domain']) or '?'}, "
            f"rozsah {', '.join(info['range']) or '?'}; {characteristics}"
            + (f"; inverzná {info['inverse']}" if info.get("inverse") else "")
            + ("; tranzitivita deklarovaná" if info.get("transitive") else "; tranzitivita nie je deklarovaná")
            + "."
        )
    for name, info in sorted(knowledge.data_properties.items()):
        property_lines.append(
            f"- {name}: dátová vlastnosť, doména {', '.join(info['domain']) or '?'}, "
            f"rozsah {', '.join(info['range']) or '?'}; "
            + ("funkčná." if info.get("functional") else "nie je funkčná.")
        )
    add("summary_properties", "Objektové a dátové vlastnosti:", property_lines)

    # Disjunktnosť
    disjoint_lines = [
        f"- {left} je disjunktná s {right}." for left, right in knowledge.direct_disjoint
    ]
    for index, group in enumerate(knowledge.disjoint_groups, start=1):
        disjoint_lines.append(f"- Skupina {index}: " + ", ".join(group) + ".")
    disjoint_lines.append(
        "- Dôsledok: jedna inštancia nemôže byť súčasne v dvoch vzájomne disjunktných triedach. "
        "Napríklad fyzický server nemožno zaradiť aj do PhysicalServer aj do VirtualServer."
    )
    add("summary_disjointness", "Disjunktnosť tried:", disjoint_lines)

    # Rozsah ontológie
    scope_lines = [
        f"- Pomenované triedy: {knowledge.counts.get('classes', 0)}.",
        f"- Objektové vlastnosti: {knowledge.counts.get('object_properties', 0)}.",
        f"- Dátové vlastnosti: {knowledge.counts.get('data_properties', 0)}.",
        f"- Pomenované inštancie: {knowledge.counts.get('individuals', 0)}.",
        f"- Uzly owl:Restriction: {knowledge.counts.get('restrictions', 0)}.",
        "- Dokumentácia modelu nie je výsledkom nového úplného OWL DL reasoningu.",
    ]
    add("summary_scope", "Rozsah ontológie:", scope_lines)

    return records


def build_ontology_knowledge(owl_path: Path | str) -> OntologyKnowledge:
    """Načíta OWL a vytvorí indexovateľné znalosti a záznamy."""
    path = Path(owl_path)
    if not path.exists():
        raise OntologyLoadError(f"OWL súbor neexistuje: {path}")

    graph = Graph()
    try:
        graph.parse(str(path), format="xml")
    except Exception as exc:
        raise OntologyLoadError(
            f"OWL súbor sa nepodarilo načítať ako RDF/XML ({path}): {exc}"
        ) from exc

    if len(graph) == 0:
        raise OntologyLoadError(f"OWL súbor je prázdny: {path}")

    # Mapa lokálnych názvov na IRIs.
    iri_by_local: dict[str, str] = {}
    for subject in graph.subjects():
        if isinstance(subject, URIRef):
            iri_by_local.setdefault(_local(subject), str(subject))
    for obj in graph.objects():
        if isinstance(obj, URIRef):
            iri_by_local.setdefault(_local(obj), str(obj))

    ontology_iri = "urn:unknown-ontology"
    ontology_node = next(graph.subjects(RDF.type, OWL.Ontology), None)
    if ontology_node is not None:
        ontology_iri = str(ontology_node)

    classes = sorted(
        {subject for subject in graph.subjects(RDF.type, OWL.Class) if isinstance(subject, URIRef)},
        key=_local,
    )
    individuals = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, OWL.NamedIndividual)
            if isinstance(subject, URIRef)
        },
        key=_local,
    )
    object_properties = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, OWL.ObjectProperty)
            if isinstance(subject, URIRef)
        },
        key=_local,
    )
    data_properties = sorted(
        {
            subject
            for subject in graph.subjects(RDF.type, OWL.DatatypeProperty)
            if isinstance(subject, URIRef)
        },
        key=_local,
    )

    class_names = [_local(item) for item in classes]
    individual_names = [_local(item) for item in individuals]

    if not classes or not individuals:
        raise OntologyLoadError(
            "OWL súbor neobsahuje očakávané pomenované triedy alebo inštancie."
        )

    knowledge = OntologyKnowledge(
        path=path,
        ontology_iri=ontology_iri,
        graph=graph,
        iri_by_local=iri_by_local,
        class_names=class_names,
        individual_names=individual_names,
    )
    knowledge.labels = {
        name: _label(graph, URIRef(iri_by_local[name]))
        for name in set(class_names) | set(individual_names)
        if name in iri_by_local
    }

    # Hierarchia tried.
    for class_name in class_names:
        iri = URIRef(knowledge.iri_by_local[class_name])
        direct = [
            _local(parent)
            for parent in graph.objects(iri, RDFS.subClassOf)
            if isinstance(parent, URIRef)
        ]
        knowledge.direct_superclasses[class_name] = list(dict.fromkeys(direct))
        knowledge.all_superclasses[class_name] = list(
            dict.fromkeys(_local(parent) for parent in _ancestors(graph, iri))
        )

    # Typy inštancií.
    for name in individual_names:
        iri = URIRef(knowledge.iri_by_local[name])
        types = [
            _local(type_iri)
            for type_iri in graph.objects(iri, RDF.type)
            if isinstance(type_iri, URIRef) and type_iri not in {OWL.NamedIndividual, OWL.Thing}
        ]
        knowledge.types[name] = list(dict.fromkeys(types))

    # Vlastnosti.
    def property_info(iri: URIRef, kind: str) -> dict:
        name = _local(iri)
        domains = [
            _local(item)
            for item in graph.objects(iri, RDFS.domain)
            if isinstance(item, URIRef)
        ]
        ranges = [
            _display_type(item)
            for item in graph.objects(iri, RDFS.range)
            if isinstance(item, URIRef)
        ]
        inverse = graph.value(iri, OWL.inverseOf)
        characteristics: list[str] = []
        for rdf_type, label in [
            (OWL.FunctionalProperty, "funkčná"),
            (OWL.InverseFunctionalProperty, "inverzne funkčná"),
            (OWL.SymmetricProperty, "symetrická"),
            (OWL.TransitiveProperty, "tranzitívna"),
            (OWL.AsymmetricProperty, "asymetrická"),
            (OWL.IrreflexiveProperty, "ireflexívna"),
            (OWL.ReflexiveProperty, "reflexívna"),
        ]:
            if (iri, RDF.type, rdf_type) in graph:
                characteristics.append(label)
        examples: list[str] = []
        if kind == "objektová":
            for subject, obj in graph.subject_objects(iri):
                if isinstance(subject, URIRef) and isinstance(obj, URIRef):
                    examples.append(f"{_local(subject)} {name} {_local(obj)}")
        else:
            for subject, obj in graph.subject_objects(iri):
                if isinstance(subject, URIRef) and isinstance(obj, Literal):
                    examples.append(f"{_local(subject)} {name} {obj}")
        return {
            "name": name,
            "iri": str(iri),
            "kind": kind,
            "domain": list(dict.fromkeys(domains)),
            "range": list(dict.fromkeys(ranges)),
            "inverse": _local(inverse) if inverse is not None else None,
            "characteristics": characteristics,
            "functional": "funkčná" in characteristics,
            "symmetric": "symetrická" in characteristics,
            "transitive": "tranzitívna" in characteristics,
            "comment": _first_literal(graph, iri, RDFS.comment),
            "examples": list(dict.fromkeys(examples))[:8],
        }

    for prop in object_properties:
        info = property_info(prop, "objektová")
        knowledge.object_properties[info["name"]] = info
    for prop in data_properties:
        info = property_info(prop, "dátová")
        knowledge.data_properties[info["name"]] = info
    knowledge.property_names = sorted(
        set(knowledge.object_properties) | set(knowledge.data_properties)
    )

    memory_property_name = "memoryGB"
    if memory_property_name not in knowledge.data_properties:
        memory_property_name = next(
            (name for name in knowledge.data_properties if name.lower() == "memorygb"),
            "",
        )
    if memory_property_name:
        memory_property_iri = URIRef(knowledge.data_properties[memory_property_name]["iri"])
    else:
        memory_property_iri = None

    if memory_property_iri is None:
        raise OntologyLoadError(
            "OWL súbor neobsahuje dátovú vlastnosť memoryGB; pamäťové kategórie nemožno overiť."
        )

    memory_bands = _find_memory_band_nodes(graph, classes, memory_property_iri)
    knowledge.memory_bands = memory_bands

    # Servery a ich vzťahy. Za server považujeme inštanciu s memoryGB alebo
    # s typom, ktorý je (cez hierarchiu) podtriedou Server.
    server_class_names = {
        name for name in class_names if name == "Server" or knowledge.is_type_of(name, "Server")
    }
    server_class_names.add("Server")
    servers: list[str] = []
    for name in individual_names:
        has_memory = (URIRef(knowledge.iri_by_local[name]), memory_property_iri, None) in graph
        types = knowledge.types.get(name, [])
        is_server_type = any(
            type_name in server_class_names
            or type_name == "Server"
            or "Server" in knowledge.all_superclasses.get(type_name, [])
            for type_name in types
        )
        if has_memory or is_server_type:
            servers.append(name)
    knowledge.server_names = sorted(servers)

    departments = [
        name
        for name in individual_names
        if any(
            type_name == "Department"
            or "Department" in knowledge.all_superclasses.get(type_name, [])
            for type_name in knowledge.types.get(name, [])
        )
    ]
    services = [
        name
        for name in individual_names
        if any(
            type_name == "Service" or "Service" in knowledge.all_superclasses.get(type_name, [])
            for type_name in knowledge.types.get(name, [])
        )
    ]
    knowledge.department_names = sorted(departments)
    knowledge.service_names = sorted(services)

    def objects_for(entity: str, predicate_name: str) -> list[str]:
        iri = URIRef(knowledge.iri_by_local[entity])
        predicate_iri = None
        if predicate_name in knowledge.object_properties:
            predicate_iri = URIRef(knowledge.object_properties[predicate_name]["iri"])
        elif predicate_name in knowledge.data_properties:
            predicate_iri = URIRef(knowledge.data_properties[predicate_name]["iri"])
        if predicate_iri is None:
            return []
        return [
            _local(obj) if isinstance(obj, URIRef) else str(obj)
            for obj in graph.objects(iri, predicate_iri)
        ]

    for name in knowledge.server_names:
        values = objects_for(name, "memoryGB")
        if values:
            try:
                knowledge.server_memory[name] = int(values[0])
            except ValueError:
                pass
        locations = objects_for(name, "location")
        if locations:
            knowledge.server_location[name] = locations[0]
        knowledge.server_managers[name] = objects_for(name, "managedBy")
        knowledge.server_services[name] = objects_for(name, "hosts")
        knowledge.server_backup[name] = objects_for(name, "usesBackupServer")
        knowledge.server_connected[name] = list(
            dict.fromkeys(
                objects_for(name, "connectedTo")
                + [
                    _local(subject)
                    for subject, obj in graph.subject_objects(
                        URIRef(knowledge.object_properties["connectedTo"]["iri"])
                    )
                    if isinstance(subject, URIRef) and obj == URIRef(knowledge.iri_by_local[name])
                ]
            )
        )

    # Opačné smery, ktoré sú v OWL deklarované ako inverzné.
    for server in knowledge.server_names:
        for department in knowledge.server_managers.get(server, []):
            knowledge.department_servers.setdefault(department, []).append(server)
        for service in knowledge.server_services.get(server, []):
            knowledge.service_hosts.setdefault(service, []).append(server)
    for department in knowledge.department_names:
        knowledge.department_supports[department] = objects_for(department, "supports")
        explicit_managed = objects_for(department, "manages")
        knowledge.department_servers[department] = list(
            dict.fromkeys(
                knowledge.department_servers.get(department, []) + explicit_managed
            )
        )
    for service in knowledge.service_names:
        explicit_hosts = objects_for(service, "hostedOn")
        derived_hosts = knowledge.service_hosts.get(service, [])
        knowledge.service_hosts[service] = list(dict.fromkeys(explicit_hosts + derived_hosts))
        knowledge.service_depends[service] = objects_for(service, "dependsOn")
        explicit_supporters = objects_for(service, "supportedBy")
        knowledge.service_supported_by[service] = list(
            dict.fromkeys(
                explicit_supporters
                + [
                    department
                    for department in knowledge.department_names
                    if service in knowledge.department_supports.get(department, [])
                ]
            )
        )

    for mapping in (
        knowledge.server_managers,
        knowledge.server_services,
        knowledge.server_backup,
        knowledge.server_connected,
        knowledge.department_servers,
        knowledge.department_supports,
        knowledge.service_hosts,
        knowledge.service_depends,
        knowledge.service_supported_by,
    ):
        for key in list(mapping):
            mapping[key] = sorted(dict.fromkeys(mapping[key]))

    knowledge.location_values = sorted(
        {location for location in knowledge.server_location.values()}
    )

    # Disjunktnosť.
    direct_disjoint: set[tuple[str, str]] = set()
    for class_name in class_names:
        iri = URIRef(knowledge.iri_by_local[class_name])
        for target in graph.objects(iri, OWL.disjointWith):
            if isinstance(target, URIRef):
                left, right = sorted((class_name, _local(target)))
                direct_disjoint.add((left, right))
    knowledge.direct_disjoint = sorted(direct_disjoint)

    groups: list[list[str]] = []
    for node in set(graph.subjects(RDF.type, OWL.AllDisjointClasses)):
        members_node = graph.value(node, OWL.members)
        members = [
            _local(item) for item in _list(graph, members_node) if isinstance(item, URIRef)
        ]
        if members:
            groups.append(members)
    knowledge.disjoint_groups = sorted(groups, key=lambda group: ", ".join(group))

    for node in set(graph.subjects(RDF.type, OWL.AllDifferent)):
        members_node = graph.value(node, OWL.distinctMembers) or graph.value(node, OWL.members)
        members = [
            _local(item) for item in _list(graph, members_node) if isinstance(item, URIRef)
        ]
        if members:
            knowledge.all_different = members
            break

    restriction_nodes = set(graph.subjects(OWL.onProperty, None))
    knowledge.restriction_count = len(restriction_nodes)
    knowledge.counts = {
        "classes": len(classes),
        "object_properties": len(object_properties),
        "data_properties": len(data_properties),
        "individuals": len(individuals),
        "restrictions": len(restriction_nodes),
        "equivalent_classes": sum(1 for _ in graph.subject_objects(OWL.equivalentClass)),
        "disjoint_groups": len(groups),
    }

    records: list[OntologyRecord] = []

    # Prehľad ontológie.
    overview_text = "\n".join(
        [
            f"Zdroj: {SOURCE_NAME}",
            "Typ záznamu: definícia",
            "Entita: ontology",
            f"IRI: {ontology_iri}",
            "",
            "Prehľad ontológie firemných serverov:",
            f"- Pomenované triedy: {len(classes)}.",
            f"- Objektové vlastnosti: {len(object_properties)}.",
            f"- Dátové vlastnosti: {len(data_properties)}.",
            f"- Pomenované inštancie: {len(individuals)}.",
            f"- Uzly owl:Restriction: {len(restriction_nodes)}.",
            "- Ontológia opisuje servery, oddelenia, služby, pamäťové kategórie a ich vzťahy.",
            "- Pamäťové pásma a lokality sú ilustračné pravidlá školského modelu.",
            "- Aplikácia nevykonáva plnohodnotný OWL DL reasoning; využíva explicitné "
            "tvrdenia a bezpečné odvodenia.",
        ]
    )
    records.append(
        OntologyRecord(
            source_name=SOURCE_NAME,
            entity_id="ontology",
            record_type="definicia",
            iri=ontology_iri,
            text=overview_text,
        )
    )
    knowledge.records_by_entity["ontology"] = overview_text

    # Triedy a ich obmedzenia.
    for class_name in class_names:
        text = _class_record(knowledge, class_name)
        knowledge.records_by_entity[f"class:{class_name}"] = text
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=class_name,
                record_type="trieda",
                iri=knowledge.iri_by_local.get(class_name, ""),
                text=text,
            )
        )
        class_iri = URIRef(knowledge.iri_by_local[class_name])
        index = 0
        for child in graph.objects(class_iri, RDFS.subClassOf):
            if isinstance(child, BNode) and graph.value(child, OWL.onProperty) is not None:
                index += 1
                records.append(_constraint_record(knowledge, class_name, index, child))

    # Vlastnosti.
    for property_name in sorted(knowledge.object_properties):
        text = _property_record(knowledge, property_name)
        knowledge.records_by_entity[f"property:{property_name}"] = text
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=property_name,
                record_type="vlastnost",
                iri=knowledge.object_properties[property_name]["iri"],
                text=text,
            )
        )
    for property_name in sorted(knowledge.data_properties):
        text = _property_record(knowledge, property_name)
        knowledge.records_by_entity[f"property:{property_name}"] = text
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=property_name,
                record_type="vlastnost",
                iri=knowledge.data_properties[property_name]["iri"],
                text=text,
            )
        )

    # Inštancie.
    for name in individual_names:
        text = _instance_record(knowledge, name)
        knowledge.records_by_entity[name] = text
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=name,
                record_type="instancia",
                iri=knowledge.iri_by_local.get(name, ""),
                text=text,
            )
        )

    # Definície pamäťových tried.
    for band in knowledge.memory_bands:
        text = "\n".join(
            [
                f"Zdroj: {SOURCE_NAME}",
                "Typ záznamu: definícia",
                f"Entita: {band.class_name}",
                f"IRI: {knowledge.iri_by_local.get(band.class_name, '')}",
                "",
                f"Pamäťová trieda {band.class_name} je definovaná ako Server "
                f"s hodnotou memoryGB v intervale {band.interval_text()}.",
                "Definícia je ekvivalentná (equivalentClass), preto pri splnení intervalu "
                "umožňuje odvodiť členstvo servera v tejto triede.",
            ]
        )
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=band.class_name,
                record_type="definicia",
                iri=knowledge.iri_by_local.get(band.class_name, ""),
                text=text,
            )
        )

    records.extend(_summary_records(knowledge))

    # Pre test a UI: zoznam záznamov.
    knowledge.records_by_id = {
        **knowledge.records_by_id,
        **{
            f"{record.record_type}:{record.entity_id}:{index}": record.text
            for index, record in enumerate(records)
        },
    }
    return knowledge


def load_ontology_records(owl_path: Path | str) -> tuple[list[OntologyRecord], OntologyKnowledge]:
    """Načíta OWL a vráti záznamy vhodné na indexovanie aj znalostný objekt."""
    knowledge = build_ontology_knowledge(owl_path)
    records: list[OntologyRecord] = []
    # Rekonštruujeme záznamy z knowledge.records_by_id. Pre indexovanie je
    # dôležité poradie a jednoznačnosť; preto ich získame priamo znovu cez
    # internú funkciu, ktorá je súčasťou build_ontology_knowledge.
    # records_by_id obsahuje všetky texty, ale nie všetky metadáta; preto
    # používame priamo tvorbu záznamov znovu (OWL je malý súbor).
    records = _build_records_from_knowledge(knowledge)
    return records, knowledge


def _build_records_from_knowledge(knowledge: OntologyKnowledge) -> list[OntologyRecord]:
    """Zostaví znovu zoznam ontologických záznamov z hotového knowledge."""
    graph = knowledge.graph
    records: list[OntologyRecord] = []

    overview_text = knowledge.records_by_entity.get("ontology", "")
    if overview_text:
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id="ontology",
                record_type="definicia",
                iri=knowledge.ontology_iri,
                text=overview_text,
            )
        )

    for class_name in knowledge.class_names:
        text = knowledge.records_by_entity.get(f"class:{class_name}", "")
        if text:
            records.append(
                OntologyRecord(
                    source_name=SOURCE_NAME,
                    entity_id=class_name,
                    record_type="trieda",
                    iri=knowledge.iri_by_local.get(class_name, ""),
                    text=text,
                )
            )
        class_iri = URIRef(knowledge.iri_by_local[class_name])
        index = 0
        for child in graph.objects(class_iri, RDFS.subClassOf):
            if isinstance(child, BNode) and graph.value(child, OWL.onProperty) is not None:
                index += 1
                records.append(_constraint_record(knowledge, class_name, index, child))

    for property_name in sorted(knowledge.object_properties):
        text = knowledge.records_by_entity.get(f"property:{property_name}", "")
        if text:
            records.append(
                OntologyRecord(
                    source_name=SOURCE_NAME,
                    entity_id=property_name,
                    record_type="vlastnost",
                    iri=knowledge.object_properties[property_name]["iri"],
                    text=text,
                )
            )
    for property_name in sorted(knowledge.data_properties):
        text = knowledge.records_by_entity.get(f"property:{property_name}", "")
        if text:
            records.append(
                OntologyRecord(
                    source_name=SOURCE_NAME,
                    entity_id=property_name,
                    record_type="vlastnost",
                    iri=knowledge.data_properties[property_name]["iri"],
                    text=text,
                )
            )

    for name in knowledge.individual_names:
        text = knowledge.records_by_entity.get(name, "")
        if text:
            records.append(
                OntologyRecord(
                    source_name=SOURCE_NAME,
                    entity_id=name,
                    record_type="instancia",
                    iri=knowledge.iri_by_local.get(name, ""),
                    text=text,
                )
            )

    for band in knowledge.memory_bands:
        text = "\n".join(
            [
                f"Zdroj: {SOURCE_NAME}",
                "Typ záznamu: definícia",
                f"Entita: {band.class_name}",
                f"IRI: {knowledge.iri_by_local.get(band.class_name, '')}",
                "",
                f"Pamäťová trieda {band.class_name} je definovaná ako Server "
                f"s hodnotou memoryGB v intervale {band.interval_text()}.",
                "Definícia je ekvivalentná (equivalentClass), preto pri splnení intervalu "
                "umožňuje odvodiť členstvo servera v tejto triede.",
            ]
        )
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=band.class_name,
                record_type="definicia",
                iri=knowledge.iri_by_local.get(band.class_name, ""),
                text=text,
            )
        )

    # Súhrny už máme v records_by_entity; ich metadáta sú definované nižšie.
    for summary_id in sorted(
        key for key in knowledge.records_by_entity if key.startswith("summary_")
    ):
        text = knowledge.records_by_entity[summary_id]
        records.append(
            OntologyRecord(
                source_name=SOURCE_NAME,
                entity_id=summary_id,
                record_type="definicia",
                iri=f"urn:rag:summary:{summary_id}",
                text=text,
            )
        )

    return records


# ---------------------------------------------------------------------------
# Pomocné funkcie pre testy a UI
# ---------------------------------------------------------------------------


def ontology_summary(knowledge: OntologyKnowledge) -> dict[str, object]:
    return {
        "ontology_iri": knowledge.ontology_iri,
        "classes": knowledge.counts.get("classes", 0),
        "object_properties": knowledge.counts.get("object_properties", 0),
        "data_properties": knowledge.counts.get("data_properties", 0),
        "individuals": knowledge.counts.get("individuals", 0),
        "restrictions": knowledge.restriction_count,
        "servers": len(knowledge.server_names),
        "memory_bands": [band.class_name for band in knowledge.memory_bands],
    }
