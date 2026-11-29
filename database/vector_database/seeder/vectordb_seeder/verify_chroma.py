import chromadb

CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
COLLECTION_NAME = "hotpotqa_paragraphs"

def verify_injection():
    print(f"Connecting to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}...")
    try:
        chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
        
        # 1. Check total count
        count = collection.count()
        print(f"\n[1] Total documents in '{COLLECTION_NAME}': {count}")
        
        if count == 0:
            print("Collection is empty!")
            return

        # 2. Inspect a few samples
        print("\n[2] Inspecting 2 sample documents:")
        samples = collection.peek(limit=2)
        for i in range(len(samples['ids'])):
            print(f"--- Sample {i+1} ---")
            print(f"ID: {samples['ids'][i]}")
            print(f"Metadata: {samples['metadatas'][i]}")
            print(f"Content snippet: {samples['documents'][i][:100]}...")

        # 3. Test a simple query (optional, requires embedding function or just checking if it runs)
        # Note: Since we use custom embeddings, a raw query here would need the same embedding model.
        # But we can at least see if we can fetch by ID or just confirm peek worked.
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    verify_injection()
