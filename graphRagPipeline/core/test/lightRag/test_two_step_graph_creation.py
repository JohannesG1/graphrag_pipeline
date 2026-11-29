from __future__ import annotations

import unittest

from lightRag.graph_creation import (
    COMPLETION_DELIMITER,
    TUPLE_DELIMITER,
    ExtractedGraph,
    PromptGraphCreator,
)
from lightRag.twoStepGraphCreation import TwoStepPromptGraphCreator
from llm import OpenAICompatibleChatClient, collect_token_usage


def _entity(name: str, description: str) -> str:
    return TUPLE_DELIMITER.join(("entity", name, description))


def _relation(source: str, target: str, keywords: str, description: str) -> str:
    return TUPLE_DELIMITER.join(
        ("relation", source, target, keywords, description)
    )


def _answer(*records: str) -> str:
    return "\n".join([*records, COMPLETION_DELIMITER])


_ENTITIES = _answer(
    _entity("Marie Curie", "Marie Curie discovered polonium."),
    _entity("Polonium", "Polonium was discovered by Marie Curie."),
)
_RELATIONS = _answer(
    _relation(
        "Marie Curie", "Polonium", "discovery", "Marie Curie discovered polonium."
    )
)
_NOTHING = _answer()


class _FakeChatClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, *, temperature: float = 0.0, max_tokens=None) -> str:
        self.calls.append({"messages": list(messages), "max_tokens": max_tokens})
        return self._responses.pop(0)

    def system_prompt(self, index: int) -> str:
        return self.calls[index]["messages"][0]["content"]

    def last_user_message(self, index: int) -> str:
        return self.calls[index]["messages"][-1]["content"]

    def example_answer(self, index: int) -> str:
        return next(
            message["content"]
            for message in self.calls[index]["messages"]
            if message["role"] == "assistant"
        )


_TEXT = "Marie Curie discovered polonium."
_TITLE = "Marie Curie"


class TwoStepGraphCreationTests(unittest.TestCase):
    def test_entities_then_relations_then_gleaning(self) -> None:
        client = _FakeChatClient([_ENTITIES, _RELATIONS, _NOTHING])

        graph = TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertEqual(len(client.calls), 3)
        self.assertEqual(
            sorted(entity.name for entity in graph.entities),
            ["Marie Curie", "Polonium"],
        )
        self.assertEqual(len(graph.relationships), 1)

    def test_the_relation_step_only_sees_the_extracted_entities(self) -> None:
        client = _FakeChatClient([_ENTITIES, _RELATIONS, _NOTHING])

        TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        relation_prompt = client.last_user_message(1)
        self.assertIn("Entities:\n- Marie Curie\n- Polonium", relation_prompt)

    def test_relations_from_the_entity_step_are_discarded(self) -> None:
        entity_step = _answer(
            _entity("Marie Curie", "Marie Curie discovered polonium."),
            _relation("Marie Curie", "Polonium", "discovery", "Too early."),
        )
        client = _FakeChatClient([entity_step, _NOTHING, _NOTHING])

        graph = TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertEqual(graph.relationships, [])

    def test_entities_without_a_relationship_are_named_for_the_gleaning(self) -> None:
        entity_step = _answer(
            _entity("Marie Curie", "Marie Curie discovered polonium."),
            _entity("Pierre Curie", "Pierre Curie worked with Marie Curie."),
            _entity("Polonium", "Polonium was discovered by Marie Curie."),
        )
        client = _FakeChatClient([entity_step, _RELATIONS, _NOTHING])

        TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        gleaning_prompt = client.last_user_message(2)
        self.assertIn("Entities without a relationship:\n- Pierre Curie", gleaning_prompt)

    def test_gleaning_records_reach_the_graph(self) -> None:
        gleaned = _answer(
            _entity("Pierre Curie", "Pierre Curie worked with Marie Curie."),
            _relation(
                "Marie Curie",
                "Pierre Curie",
                "collaboration",
                "Marie Curie worked with Pierre Curie.",
            ),
        )
        client = _FakeChatClient([_ENTITIES, _RELATIONS, gleaned])

        graph = TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertIn("Pierre Curie", [entity.name for entity in graph.entities])
        self.assertEqual(len(graph.relationships), 2)

    def test_empty_text_makes_no_call(self) -> None:
        client = _FakeChatClient([])

        graph = TwoStepPromptGraphCreator(client).create("   ", _TITLE)

        self.assertEqual(client.calls, [])
        self.assertEqual(graph, ExtractedGraph())

    def test_a_first_step_without_entities_stops_the_run(self) -> None:
        client = _FakeChatClient([_NOTHING])

        graph = TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertEqual(len(client.calls), 1)
        self.assertEqual(graph, ExtractedGraph())

    def test_gleaning_can_be_switched_off(self) -> None:
        client = _FakeChatClient([_ENTITIES, _RELATIONS])

        TwoStepPromptGraphCreator(client, max_gleaning=0).create(_TEXT, _TITLE)

        self.assertEqual(len(client.calls), 2)


class ChainOfThoughtTests(unittest.TestCase):
    """Der Schalter muss Anweisung und Beispiel gemeinsam umstellen."""

    def _create(self, chain_of_thought: bool) -> _FakeChatClient:
        client = _FakeChatClient([_ENTITIES, _RELATIONS, _NOTHING])
        TwoStepPromptGraphCreator(
            client, use_chain_of_thought=chain_of_thought
        ).create(_TEXT, _TITLE)
        return client

    def test_enabled_asks_for_an_analysis_section(self) -> None:
        client = self._create(True)

        for index in range(3):
            with self.subTest(call=index):
                self.assertIn("`ANALYSIS:`", client.system_prompt(index))
                self.assertIn("Think before answering", client.system_prompt(index))
                self.assertIn("ANALYSIS:", client.example_answer(index))

    def test_disabled_removes_it_from_prompt_and_example(self) -> None:
        client = self._create(False)

        for index in range(3):
            with self.subTest(call=index):
                self.assertNotIn("ANALYSIS", client.system_prompt(index))
                self.assertNotIn("Think before answering", client.system_prompt(index))
                self.assertNotIn("ANALYSIS", client.example_answer(index))
                self.assertIn(
                    "Answer with the records only", client.system_prompt(index)
                )

    def test_the_reasoning_never_reaches_the_graph(self) -> None:
        reasoned = f"ANALYSIS:\nMarie Curie is the subject.\nFINAL:\n{_ENTITIES}"
        client = _FakeChatClient([reasoned, _RELATIONS, _NOTHING])

        graph = TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertEqual(
            sorted(entity.name for entity in graph.entities),
            ["Marie Curie", "Polonium"],
        )


class _UsageResponse:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, content: str) -> None:
        self._payload = {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
            },
        }

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _QueuedSession:
    def __init__(self, contents: list[str]) -> None:
        self._responses = [_UsageResponse(content) for content in contents]

    def mount(self, prefix: str, adapter: object) -> None:
        return None

    def post(self, url: str, **kwargs):
        return self._responses.pop(0)


class TokenLabelTests(unittest.TestCase):
    def test_every_step_is_recorded_under_its_own_label(self) -> None:
        client = OpenAICompatibleChatClient(
            api_base="https://example.test/v1",
            model="test-model",
            max_retries=0,
            session=_QueuedSession([_ENTITIES, _RELATIONS, _NOTHING]),
        )

        with collect_token_usage() as records:
            TwoStepPromptGraphCreator(client).create(_TEXT, _TITLE)

        self.assertEqual(
            [record.label for record in records],
            ["entity_extraction", "relation_extraction", "gleaning_1"],
        )


class DropInTests(unittest.TestCase):
    def test_both_creators_share_constructor_and_contract(self) -> None:
        for creator_class in (PromptGraphCreator, TwoStepPromptGraphCreator):
            with self.subTest(creator=creator_class.__name__):
                creator = creator_class(_FakeChatClient([]), max_gleaning=1)
                self.assertEqual(creator.create("", ""), ExtractedGraph())


if __name__ == "__main__":
    unittest.main()
