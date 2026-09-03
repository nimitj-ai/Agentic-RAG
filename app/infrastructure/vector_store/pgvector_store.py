"""
PGVector-backed vector store using SQLAlchemy + pgvector extension.
Replaces Milvus as the vector storage backend.
"""
import logging
import json
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from sqlalchemy import create_engine, text, Column, String, Text, Integer, Float, JSON
from sqlalchemy.orm import Session, sessionmaker, declarative_base

from app.core.settings import Settings

logger = logging.getLogger(__name__)

# Synchronous engine for vector operations (pgvector operations are CPU-bound, not I/O-bound)
_sync_url = Settings.DATABASE_URL.replace("+asyncpg", "").replace("sqlite+aiosqlite", "sqlite")
if "postgresql" in _sync_url and "+asyncpg" not in Settings.DATABASE_URL:
    pass  # already sync
elif "postgresql" in Settings.DATABASE_URL:
    _sync_url = Settings.DATABASE_URL.replace("+asyncpg", "+psycopg2")

# For PostgreSQL, use psycopg2 sync driver
SYNC_DATABASE_URL = Settings.DATABASE_URL.replace("+asyncpg", "+psycopg2").replace("sqlite+aiosqlite", "sqlite")


class PGVectorStore:
    """
    Vector store backed by PostgreSQL with pgvector extension.
    Creates separate tables for chunks, entities, and relationships
    with vector similarity search capabilities.
    """

    def __init__(self, database_url: Optional[str] = None, embed_dim: int = 384):
        self.database_url = database_url or SYNC_DATABASE_URL
        self.embed_dim = embed_dim
        self.engine = None
        self.session_factory = None
        self._initialized = False

    def connect(self):
        """Create engine and initialize pgvector extension + tables."""
        if self._initialized:
            return

        try:
            self.engine = create_engine(self.database_url, pool_pre_ping=True, pool_size=5)
            self.session_factory = sessionmaker(bind=self.engine)

            with self.engine.connect() as conn:
                # Enable pgvector extension
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()

                # Create tables
                self._create_tables(conn)
                conn.commit()

            self._initialized = True
            logger.info("PGVectorStore connected and initialized successfully.")
        except Exception as e:
            logger.error(f"PGVectorStore connection failed: {e}")
            raise

    def _create_tables(self, conn):
        """Create the vector-enabled tables for chunks, entities, and relationships."""
        dim = self.embed_dim

        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id VARCHAR(64) PRIMARY KEY,
                chunk_id VARCHAR(64) NOT NULL,
                document_id VARCHAR(64) NOT NULL,
                chunk_text TEXT NOT NULL,
                metadata JSONB DEFAULT '{{}}',
                vector vector({dim}),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS entities (
                id VARCHAR(64) PRIMARY KEY,
                entity_id VARCHAR(128) NOT NULL,
                entity_name VARCHAR(512) NOT NULL,
                entity_type VARCHAR(128) NOT NULL,
                properties JSONB DEFAULT '{{}}',
                vector vector({dim}),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS relationships (
                id VARCHAR(64) PRIMARY KEY,
                relationship_id VARCHAR(128) NOT NULL,
                source_entity VARCHAR(512) NOT NULL,
                target_entity VARCHAR(512) NOT NULL,
                relationship_type VARCHAR(256) NOT NULL,
                properties JSONB DEFAULT '{{}}',
                vector vector({dim}),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        # Create vector indexes for fast similarity search (IVFFlat)
        # Using cosine distance
        for table in ["document_chunks", "entities", "relationships"]:
            try:
                conn.execute(text(f"""
                    CREATE INDEX IF NOT EXISTS idx_{table}_vector 
                    ON {table} USING ivfflat (vector vector_cosine_ops)
                    WITH (lists = 100)
                """))
            except Exception:
                # IVFFlat requires data to build, create HNSW instead for empty tables
                try:
                    conn.execute(text(f"""
                        CREATE INDEX IF NOT EXISTS idx_{table}_vector_hnsw
                        ON {table} USING hnsw (vector vector_cosine_ops)
                    """))
                except Exception as idx_err:
                    logger.warning(f"Could not create vector index for {table}: {idx_err}")

        logger.info("PGVector tables and indexes created/verified.")

    def _get_session(self) -> Session:
        if not self._initialized:
            self.connect()
        return self.session_factory()

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Insert chunk records with vectors into document_chunks table."""
        if not chunks:
            return {"inserted_count": 0}

        session = self._get_session()
        try:
            for chunk in chunks:
                vector_str = self._vector_to_str(chunk.get("vector", []))
                session.execute(
                    text("""
                        INSERT INTO document_chunks (id, chunk_id, document_id, chunk_text, metadata, vector)
                        VALUES (:id, :chunk_id, :document_id, :chunk_text, :metadata, :vector)
                        ON CONFLICT (id) DO UPDATE SET 
                            chunk_text = EXCLUDED.chunk_text,
                            metadata = EXCLUDED.metadata,
                            vector = EXCLUDED.vector
                    """),
                    {
                        "id": chunk.get("chunk_id", str(uuid4())),
                        "chunk_id": chunk.get("chunk_id", str(uuid4())),
                        "document_id": chunk.get("document_id", "unknown"),
                        "chunk_text": chunk.get("chunk_text", ""),
                        "metadata": json.dumps(chunk.get("metadata", {})),
                        "vector": vector_str,
                    },
                )
            session.commit()
            logger.info(f"Inserted {len(chunks)} chunks into PGVector.")
            return {"inserted_count": len(chunks)}
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to insert chunks: {e}")
            raise
        finally:
            session.close()

    def insert_entities(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Insert entity records with vectors into entities table."""
        if not entities:
            return {"inserted_count": 0}

        session = self._get_session()
        try:
            for entity in entities:
                vector_str = self._vector_to_str(entity.get("vector", []))
                session.execute(
                    text("""
                        INSERT INTO entities (id, entity_id, entity_name, entity_type, properties, vector)
                        VALUES (:id, :entity_id, :entity_name, :entity_type, :properties, :vector)
                        ON CONFLICT (id) DO UPDATE SET
                            entity_name = EXCLUDED.entity_name,
                            entity_type = EXCLUDED.entity_type,
                            properties = EXCLUDED.properties,
                            vector = EXCLUDED.vector
                    """),
                    {
                        "id": entity.get("entity_id", str(uuid4())),
                        "entity_id": entity.get("entity_id", str(uuid4())),
                        "entity_name": entity.get("entity_name", ""),
                        "entity_type": entity.get("entity_type", ""),
                        "properties": json.dumps(entity.get("properties", {})),
                        "vector": vector_str,
                    },
                )
            session.commit()
            logger.info(f"Inserted {len(entities)} entities into PGVector.")
            return {"inserted_count": len(entities)}
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to insert entities: {e}")
            raise
        finally:
            session.close()

    def insert_relationships(self, relationships: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Insert relationship records with vectors into relationships table."""
        if not relationships:
            return {"inserted_count": 0}

        session = self._get_session()
        try:
            for rel in relationships:
                vector_str = self._vector_to_str(rel.get("vector", []))
                session.execute(
                    text("""
                        INSERT INTO relationships (id, relationship_id, source_entity, target_entity, relationship_type, properties, vector)
                        VALUES (:id, :rel_id, :source, :target, :rel_type, :properties, :vector)
                        ON CONFLICT (id) DO UPDATE SET
                            source_entity = EXCLUDED.source_entity,
                            target_entity = EXCLUDED.target_entity,
                            relationship_type = EXCLUDED.relationship_type,
                            properties = EXCLUDED.properties,
                            vector = EXCLUDED.vector
                    """),
                    {
                        "id": rel.get("relationship_id", str(uuid4())),
                        "rel_id": rel.get("relationship_id", str(uuid4())),
                        "source": rel.get("source_entity", ""),
                        "target": rel.get("target_entity", ""),
                        "rel_type": rel.get("relationship_type", ""),
                        "properties": json.dumps(rel.get("properties", {})),
                        "vector": vector_str,
                    },
                )
            session.commit()
            logger.info(f"Inserted {len(relationships)} relationships into PGVector.")
            return {"inserted_count": len(relationships)}
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to insert relationships: {e}")
            raise
        finally:
            session.close()

    def search_chunks(
        self,
        query_embedding: List[float],
        limit: int = 5,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform vector similarity search over document chunks."""
        return self._search_table("document_chunks", query_embedding, limit, filter_expr)

    def search_entities(
        self,
        query_embedding: List[float],
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Perform vector similarity search over entities."""
        return self._search_table("entities", query_embedding, limit)

    def search_relationships(
        self,
        query_embedding: List[float],
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Perform vector similarity search over relationships."""
        return self._search_table("relationships", query_embedding, limit)

    def _search_table(
        self,
        table: str,
        query_embedding: List[float],
        limit: int = 5,
        filter_expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Generic vector similarity search on a given table."""
        session = self._get_session()
        try:
            vector_str = self._vector_to_str(query_embedding)
            where_clause = f"AND ({filter_expr})" if filter_expr else ""

            query = text(f"""
                SELECT *, 1 - (vector <=> CAST(:qvec AS vector)) AS score
                FROM {table}
                WHERE vector IS NOT NULL {where_clause}
                ORDER BY vector <=> CAST(:qvec AS vector)
                LIMIT :lim
            """)

            rows = session.execute(query, {"qvec": vector_str, "lim": limit}).mappings().all()
            results = []
            for row in rows:
                record = dict(row)
                # Remove the raw vector from results for efficiency
                record.pop("vector", None)
                # Parse metadata JSON string back to dict
                if isinstance(record.get("metadata"), str):
                    try:
                        record["metadata"] = json.loads(record["metadata"])
                    except (json.JSONDecodeError, TypeError):
                        pass
                if isinstance(record.get("properties"), str):
                    try:
                        record["properties"] = json.loads(record["properties"])
                    except (json.JSONDecodeError, TypeError):
                        pass
                results.append(record)

            return results
        except Exception as e:
            logger.error(f"PGVector search on {table} failed: {e}")
            return []
        finally:
            session.close()

    def get_relationships_by_source(self, source_entity: str) -> List[Dict[str, Any]]:
        """Query relationships where source_entity matches."""
        session = self._get_session()
        try:
            rows = session.execute(
                text("SELECT * FROM relationships WHERE source_entity = :source"),
                {"source": source_entity},
            ).mappings().all()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to query relationships by source: {e}")
            return []
        finally:
            session.close()

    def get_relationships_by_target(self, target_entity: str) -> List[Dict[str, Any]]:
        """Query relationships where target_entity matches."""
        session = self._get_session()
        try:
            rows = session.execute(
                text("SELECT * FROM relationships WHERE target_entity = :target"),
                {"target": target_entity},
            ).mappings().all()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to query relationships by target: {e}")
            return []
        finally:
            session.close()

    def delete_by_document_id(self, document_id: str) -> bool:
        """Delete all chunks for a given document."""
        session = self._get_session()
        try:
            session.execute(
                text("DELETE FROM document_chunks WHERE document_id = :doc_id"),
                {"doc_id": document_id},
            )
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to delete document chunks: {e}")
            return False
        finally:
            session.close()

    def disconnect(self):
        """Dispose engine connections."""
        if self.engine:
            self.engine.dispose()
            logger.info("PGVectorStore disconnected.")

    @staticmethod
    def _vector_to_str(vector: List[float]) -> str:
        """Convert a list of floats to pgvector string format: '[0.1,0.2,...]'"""
        if not vector:
            return None
        return "[" + ",".join(str(float(v)) for v in vector) + "]"
