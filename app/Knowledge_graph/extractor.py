import json

from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.llm.factory import create_llm_client
from .models import ExtractedGraph
from app.infrastructure.llm.prompts import SYSTEM_PROMPT

from app.Knowledge_graph.models import (
    Entity,
    Relationship,
    ExtractedGraph,
)

class KnowledgeExtractor:
    def __init__(self, llm_client:BaseLLM | None = None):
        self.llm_client = create_llm_client() or llm_client

    def extract(self, chunk_text: str) -> ExtractedGraph:

        response = self.llm_client.chat(
             system_prompt=SYSTEM_PROMPT, 
             user_prompt=chunk_text
             )

        response = json.loads(response)

        entities = [
            Entity(
                entity_id=item["entity_name"],
                entity_name=item["entity_name"],
                entity_type=item["entity_type"],
            )
            for item in response["entities"]
        ]

        relationships = [

            Relationship(
                
                relationship_id=f"{item['source_entity']}_{item['target_entity']}",

                source_entity=item["source_entity"],

                target_entity=item["target_entity"],

                relationship_type=item["relationship_type"],

            )

            for item in response["relationships"]

        ]

        return ExtractedGraph(

            entities=entities,
            relationships=relationships,
        )


