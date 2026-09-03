from uuid import uuid4
from app.Knowledge_graph.models import Entity, Relationship, ExtractedGraph

class GraphNormalizer:
    def normalize(self, graph:ExtractedGraph) -> ExtractedGraph:
        """
        Normalizes the extracted graph by ensuring unique IDs for entities and relationships.
        """
        normalized_entities = []
        entity_lookup = {}

        # Normalize entities
        for entity in graph.entities:
            name = entity.entity_name.strip().lower()
            if name in entity_lookup:
                continue  
            entity_lookup[name] = entity.entity_id
            normalized_entities.append(entity)

        normalized_relationships = []

        # Normalize relationships
        for relationship in graph.relationships:

            source = relationship.source_entity.strip().lower() if relationship.source_entity else None
            target = relationship.target_entity.strip().lower() if relationship.target_entity else None

            if source in entity_lookup:
                relationship.source_entity = entity_lookup[source]
            if target in entity_lookup:
                relationship.target_entity = entity_lookup[target]

            relationship.relationship_id = str(uuid4())
            normalized_relationships.append(relationship)

        return ExtractedGraph(
                entities=normalized_entities, 
                relationships=normalized_relationships
                )

            
            