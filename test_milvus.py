from pymilvus import MilvusClient

client = MilvusClient("http://localhost:19530")
if "test_col" in client.list_collections():
    client.drop_collection("test_col")

client.create_collection(
    collection_name="test_col",
    dimension=5,
    auto_id=True
)

data = [{"chunk_id": "c1", "document_id": "d1", "vector": [1.0, 2.0, 3.0, 4.0, 5.0]}]
client.insert("test_col", data)
print("Insert successful!")
