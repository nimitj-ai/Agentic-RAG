# Import YOUR app's client wrapper which handles initialization
from app.infrastructure.vector_store.milvus_client import MilvusClient

# Import the raw pymilvus client just for checking the database
from pymilvus import MilvusClient as PymilvusClient

# 1. Initialize your app's wrapper (this creates the collections)
app_client = MilvusClient()

# 2. Check the raw database collections to verify they are stored
client = PymilvusClient("./milvus_demo.db")
print(client.list_collections())
