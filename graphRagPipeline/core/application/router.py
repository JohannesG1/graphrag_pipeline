from fastapi import APIRouter, Depends
from objects import TextChunk
from GraphCreation import get_GraphCreationService, GraphCreationService
from db.EntityProcessService import getEntityProcessService, EntityProcessService

hybridRouter = APIRouter(prefix="/hybridKG", tags=["hybrid"])

