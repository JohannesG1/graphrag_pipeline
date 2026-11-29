from enum import Enum
from pydantic import BaseModel, Field
from typing import List, Optional, Any, Literal, Tuple


class Status(Enum):
    PENDING = 1
    FINISHED = 2
    FAILED = 3


class Document(BaseModel):
    name: str
    text: str


class TextChunk(BaseModel):
    id: Optional[str] = None
    chunkNr: Optional[int] = None
    document: Optional[str] = None
    text: str = ""
    embedding: Optional[List[float]] = None
    meta: Optional[Any] = None

    @staticmethod
    def createFromText(text: str):
        return TextChunk(chunkNr=None, id=None, document=None, text=text, embedding=None, meta=None)


EntityType = Literal[
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "GPE",  # country, city, state, etc.
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LANGUAGE",
    "NORP",  # nationality, religious, or political group
    "DATE",
    "TIME",
    "MONEY",
    "PERCENT",
    "QUANTITY",
    "ORDINAL",
    "CARDINAL",
    "OTHER",
]

DIRECTION = Literal["outgoing", "incoming"]


class BaseTextEntity(BaseModel):
    """A text entity extracted from the source text."""
    entityType: EntityType = Field(description="The entity category. Must be one of the supported EntityType values.")
    name: str = Field(
        description="The exact entity surface form as written in the source text. " "Do not normalize, expand, paraphrase, or include unnecessary articles.")

    def getKey(self) -> str:
        return f"{self.name}_{self.entityType}"


class TextEntity(BaseTextEntity):
    description: str = Field(
        description="A short, source-grounded description that identifies the entity's role " "or context. Do not add facts that are not supported by the source text.", )

    def getKey(self) -> str:
        return f"{self.name}_{self.entityType}"

    def getTextRepresentation(self) -> str:
        return f"Name: {self.name}, type: {self.entityType}, Description: {self.description}"


class BaseRelation(BaseModel):
    subject: str
    subjectType: EntityType
    predicate: str
    object: str
    objectType: EntityType


class Relation(BaseRelation):
    description: Optional[str]


class EntityRelation(Relation):
    weight: int
    direction: Optional[DIRECTION]
    embedding: Optional[List[float]] = []

    def toTuple(self) -> tuple[str, str, float]:
        return self.subject, self.object, self.weight


class FoundEntitiesAndRelationsInChunk(BaseModel):
    entities: List[TextEntity | BaseTextEntity]
    textChunk: TextChunk
    relations: List[Relation | BaseRelation]


class ChunkEntities(BaseModel):
    entitiesResponse: List[TextEntity]
    chunk: TextChunk


class EntityRef(BaseModel):
    entityName: str
    type: EntityType

    def getKey(self) -> str:
        return f"{self.entityName}_{self.type}"


class NodeWeightInfo(EntityRef):
    weight: int

    def getRef(self):
        return EntityRef(entityName=self.entityName, type=self.type)


class EntityInfo(EntityRef):
    descriptions: List[str] = Field(default_factory=list)


class EntityBase(EntityInfo):
    references: List[TextChunk] = Field(default_factory=list)


class Entity(EntityBase):
    relations: List[EntityRelation] = Field(default_factory=list)
    weight: Optional[int] = 1
    embedding: Optional[List[float]] = []
    retrievalScore: Optional[float] = None
    referenced_in_documents: Optional[int] = None

    def toEntityInfo(self) -> EntityInfo:
        return EntityInfo(entityName=self.entityName, type=self.type, descriptions=self.descriptions)

    def __str__(self):
        return f"name: {self.entityName}, type: {self.type}"

    def getRef(self):
        return EntityRef(entityName=self.entityName, type=self.type)


class HipoRAG_Node(BaseModel):
    basis: float
    specificity: float
    retrievalScore: float
    w: float


class RetrievedEntity(EntityBase):
    hopDistance: int = Field(ge=0)
    isEntryPoint: bool = False


class RetrievedRelation(EntityRelation):
    relationshipId: str


class CommunityNode(BaseModel):
    cluster: int
    description: str = ""
    level: int = 0
    parent: Optional[int]
    entitiesIDs: list[Tuple[str, str]] = []


class Message(BaseModel):
    trace: str
    messageType: str
    data: str
    timestamp: float


class Graph(BaseModel):
    document: Optional[Document]
    foundEntitiesAndRelationsInChunks: List[FoundEntitiesAndRelationsInChunk]
    entities: List[Entity]
    communities: List[CommunityNode]

    @staticmethod
    def empty():
        return Graph(foundEntitiesAndRelationsInChunks=[], entities=[], communities=[], document=None)


class DocumentStatus(BaseModel):
    filename: str
    status: Status
    trace: str
    document: Document


class StatusUpdate(BaseModel):
    status: Status
    filename: str
    trace: str


class RetrievalRequest(BaseModel):
    question: str = Field(
        ...,
        examples=[
            "Were Scott Derrickson and Ed Wood of the same nationality?"
        ],
        description="The question used to identify graph entry-point entities.",
    )

    maxHops: int = Field(
        default=1,
        ge=0,
        le=4,
        description="Maximum graph distance to traverse from each entry point.",
    )


class WalkOnGraphPureKGRetrieval(BaseModel):
    text: str


class HippoRagRetrieval(BaseModel):
    question: str
    message: Optional[str] = None
    seedEntities: List[TextEntity]
    retrievedEntities: List[tuple[float, Entity]]

    @staticmethod
    def createEmpty(question: str = "empty", message: Optional[str] = None):
        return HippoRagRetrieval(question=question, seedEntities=[], retrievedEntities=[], message=message)


class HybridKgRetrieval(BaseModel):
    text: str
    textchunks: List[TextChunk] = Field(default_factory=list)

    @staticmethod
    def createEmpty(question: str = "empty"):
        return HybridKgRetrieval(text=question,
                                 textchunks=[])


class PureKgRetrieval(BaseModel):
    text: str
    maxHops: int = Field(ge=0)
    entryPointEntityKeys: List[EntityRef] = Field(default_factory=list)
    entities: List[RetrievedEntity] = Field(default_factory=list)
    relations: List[RetrievedRelation] = Field(default_factory=list)

    @staticmethod
    def createEmpty(question: str = "empty"):
        return PureKgRetrieval(text=question,
                               maxHops=0,
                               entryPointEntityKeys=[],
                               entities=[],
                               relations=[])


class RelationRef(BaseModel):
    subject_idx: int
    predicate: str
    object_idx: int
    description: str
