from app.services.vector_store import list_documents

documents = list_documents()

print("Total documents:", len(documents))

for document in documents:
    print(document)