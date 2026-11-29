from objects import TextEntity
from steps.tripletExtraction.relationExtraction.GlirelRelationExtraction import GLiRELRelationExtractor


def run_test():
    # Define the ontology (allowed relations)
    ontology = [
        # "founder of",
        # "CEO of",
        # "subsidiary of",
        # "headquarters location",
        # "spouse"
    ]

    # Initialize our pipeline component
    extractor = GLiRELRelationExtractor(allowed_relations=ontology, threshold=0.1)

    # ----------------------------------
    # Test Case 1: Standard Extraction
    # ----------------------------------
    text_1 = "Elon Musk is the CEO of Tesla and founded SpaceX in California."
    entities_1 = [
        TextEntity(name="Elon Musk", description="", entityType=""),
        TextEntity(name="Tesla", description="", entityType=""),
        TextEntity(name="SpaceX", description="", entityType=""),
        TextEntity(name="California", description="", entityType="")  # Including an extra entity to ensure it ignores unrelated ones
    ]

    print(f"\n{'-' * 40}\nTest Case 1: Standard Extraction\n{'-' * 40}")
    print(f"Text: {text_1}")
    relations_1 = extractor.forward(text=text_1, entities=entities_1)

    for r in relations_1:
        print(f"✅ EXTRACTED: {r.subject} -> {r.predicate} -> {r.object}")




if __name__ == "__main__":
    run_test()