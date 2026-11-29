"""Loads a subset of the English WikiNER dataset as sentence/gold-entity pairs."""
from dataclasses import dataclass, field
from typing import List, Optional

from datasets import load_dataset
from nltk.tokenize.treebank import TreebankWordDetokenizer

WIKINER_DATASET = "mnaguib/WikiNER"
WIKINER_LANGUAGE = "en"

# The `mnaguib/WikiNER` mirror stores `ner_tags` as a plain int64 sequence, not a
# ClassLabel, so its names aren't recoverable from `dataset.features`. This order
# is from the dataset card (https://huggingface.co/datasets/mnaguib/WikiNER) and is
# only used as a fallback when the dynamic ClassLabel lookup below finds nothing.
_FALLBACK_TAG_NAMES = ["O", "LOC", "PER", "MISC", "ORG"]


@dataclass
class GoldEntity:
    text: str
    entityType: str  # WikiNER label: PER, ORG, LOC or MISC


@dataclass
class WikiNerExample:
    sentence: str
    goldEntities: List[GoldEntity] = field(default_factory=list)


def _resolveTagNames(dataset) -> List[str]:
    feature = dataset.features["ner_tags"].feature
    names = getattr(feature, "names", None)
    if names:
        return list(names)
    return _FALLBACK_TAG_NAMES


def _mergeTaggedTokens(
        tokens: List[str],
        tagIds: List[int],
        tagNames: List[str],
        detokenizer: TreebankWordDetokenizer,
) -> List[GoldEntity]:
    # WikiNER tags are flat (PER/ORG/LOC/MISC/O, no B-/I- prefixes) - a type change always starts a new span.
    entities: List[GoldEntity] = []
    current: List[str] = []
    currentType: Optional[str] = None
    for token, tagId in zip(tokens, tagIds):
        tagName = tagNames[tagId]
        if tagName == "O":
            if current:
                entities.append(GoldEntity(text=detokenizer.detokenize(current), entityType=currentType))
                current = []
                currentType = None
            continue
        if tagName != currentType:
            if current:
                entities.append(GoldEntity(text=detokenizer.detokenize(current), entityType=currentType))
            current = [token]
            currentType = tagName
        else:
            current.append(token)
    if current:
        entities.append(GoldEntity(text=detokenizer.detokenize(current), entityType=currentType))
    return entities


def loadWikiNerSubset(amount: int, split: str = "test") -> List[WikiNerExample]:
    """Loads the first `amount` rows of the English WikiNER split, or all rows if `amount` <= 0."""
    dataset = load_dataset(WIKINER_DATASET, WIKINER_LANGUAGE, split=split)
    if amount > 0:
        dataset = dataset.select(range(min(amount, len(dataset))))
    tagNames = _resolveTagNames(dataset)
    detokenizer = TreebankWordDetokenizer()
    examples: List[WikiNerExample] = []
    maxTagId = -1
    for row in dataset:
        maxTagId = max(maxTagId, max(row["ner_tags"], default=-1))
        sentence = detokenizer.detokenize(row["words"])
        goldEntities = _mergeTaggedTokens(row["words"], row["ner_tags"], tagNames, detokenizer)
        examples.append(WikiNerExample(sentence=sentence, goldEntities=goldEntities))
    if maxTagId >= len(tagNames):
        raise ValueError(
            f"WikiNER tag id {maxTagId} exceeds known tag names {tagNames}; the "
            f"'{WIKINER_DATASET}' label scheme may have changed - inspect "
            f"dataset.features['ner_tags'] directly and update _FALLBACK_TAG_NAMES."
        )
    return examples
