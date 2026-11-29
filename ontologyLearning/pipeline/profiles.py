"""Profile: die von Hand gesetzte Oberklassenebene je Korpusart.

Die Oberklassen werden nicht gelernt, sondern vorgegeben. Sie sind zugleich der
Merge-Vertrag zwischen mehreren Modulontologien: nur wenn alle Module gegen
dieselben Oberklassen modellieren, lassen sie sich spaeter zusammenfuehren.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UpperClass:
    id: str
    label: str
    description: str


@dataclass(frozen=True)
class UpperProperty:
    id: str
    label: str
    domain: str
    range: str
    description: str


@dataclass(frozen=True)
class Profile:
    """Sprache, Oberklassen und ein kurzer Domaenenhinweis fuer die Prompts."""

    name: str
    language: str
    base_iri: str
    guidance: str
    upper_classes: tuple[UpperClass, ...]
    upper_properties: tuple[UpperProperty, ...] = ()

    @property
    def upper_class_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.upper_classes)

    def render_upper_classes(self) -> str:
        return "\n".join(
            f"- {item.id} ({item.label}): {item.description}"
            for item in self.upper_classes
        )


ERP_MANUAL = Profile(
    name="erp_manual",
    language="de",
    base_iri="https://thl.example/onto/erp#",
    guidance=(
        "Der Text stammt aus dem Benutzerhandbuch einer ERP-Software. "
        "Fachbegriffe, Transaktionen, Masken und Felder sind Klassen der Domaene, "
        "keine Individuen. Ein konkreter Beispieldatensatz im Text ist ein Individuum."
    ),
    upper_classes=(
        UpperClass("Modul", "Modul", "Fachlich abgegrenzter Teil der Software, etwa Finanzbuchhaltung oder Materialwirtschaft."),
        UpperClass("Transaktion", "Transaktion", "Aufrufbare Funktion der Software mit eigenem Einstiegspunkt."),
        UpperClass("Geschaeftsobjekt", "Geschaeftsobjekt", "Fachlicher Datengegenstand wie Beleg, Auftrag, Stammsatz oder Konto."),
        UpperClass("Maske", "Maske", "Bildschirmoberflaeche, Dialog oder Register der Software."),
        UpperClass("Feld", "Feld", "Einzelnes Eingabe- oder Anzeigefeld einer Maske."),
        UpperClass("Rolle", "Rolle", "Benutzerrolle, Berechtigung oder organisatorische Zustaendigkeit."),
        UpperClass("Vorgang", "Vorgang", "Fachlicher Ablauf aus mehreren Schritten, etwa Rechnungspruefung."),
        UpperClass("Schritt", "Schritt", "Einzelne Handlungsanweisung innerhalb eines Vorgangs."),
        UpperClass("Voraussetzung", "Voraussetzung", "Bedingung, die vor einem Vorgang oder Schritt erfuellt sein muss."),
        UpperClass("Meldung", "Meldung", "System-, Fehler- oder Warnmeldung mit fachlicher Bedeutung."),
        UpperClass("Einstellung", "Einstellung", "Customizing-, Konfigurations- oder Parameterwert."),
        UpperClass("Kennzahl", "Kennzahl", "Berechnete oder ausgewiesene betriebswirtschaftliche Groesse."),
    ),
    upper_properties=(
        UpperProperty("hatTeil", "hat Teil", "Modul", "Transaktion", "Strukturelle Zerlegung entlang der Softwaregliederung."),
        UpperProperty("verarbeitet", "verarbeitet", "Transaktion", "Geschaeftsobjekt", "Eine Funktion liest oder veraendert ein Geschaeftsobjekt."),
        UpperProperty("enthaeltFeld", "enthaelt Feld", "Maske", "Feld", "Eine Maske zeigt ein Feld an."),
        UpperProperty("setztVoraus", "setzt voraus", "Vorgang", "Voraussetzung", "Ein Ablauf verlangt eine erfuellte Bedingung."),
        UpperProperty("folgtAuf", "folgt auf", "Schritt", "Schritt", "Reihenfolge innerhalb eines Vorgangs."),
    ),
)


ENCYCLOPEDIC = Profile(
    name="encyclopedic",
    language="en",
    base_iri="https://thl.example/onto/enc#",
    guidance=(
        "The text consists of encyclopedic paragraphs. Named individuals such as "
        "specific people, films or cities are individuals; the categories they "
        "belong to are classes."
    ),
    upper_classes=(
        UpperClass("Person", "Person", "A human being, real or fictional."),
        UpperClass("Organization", "Organization", "A company, band, team, institution or other collective agent."),
        UpperClass("Location", "Location", "A place, region, building or geographic feature."),
        UpperClass("Work", "Work", "A created work such as a film, album, book or song."),
        UpperClass("Event", "Event", "Something that happened at a time, such as a battle, election or award ceremony."),
        UpperClass("Artifact", "Artifact", "A physical object or product that is not a creative work."),
        UpperClass("Concept", "Concept", "An abstract notion, discipline, method or category."),
        UpperClass("TemporalEntity", "Temporal entity", "A year, period, era or other time span."),
        UpperClass("Quantity", "Quantity", "A measure, amount or unit."),
    ),
    upper_properties=(
        UpperProperty("memberOf", "member of", "Person", "Organization", "A person belongs to an organization."),
        UpperProperty("locatedIn", "located in", "Location", "Location", "Spatial containment."),
        UpperProperty("createdBy", "created by", "Work", "Person", "Authorship or creation."),
        UpperProperty("participatedIn", "participated in", "Person", "Event", "An agent took part in an event."),
    ),
)


PROFILES: dict[str, Profile] = {
    ERP_MANUAL.name: ERP_MANUAL,
    ENCYCLOPEDIC.name: ENCYCLOPEDIC,
}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError as error:
        available = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unbekanntes Profil '{name}'. Verfuegbar: {available}") from error
