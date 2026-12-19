from rag_agent.text_splitter import split_document

cases = [
    None,
    {},
    {"source": "manual.txt", "text": ""},
    {"source": "manual.txt", "text": "hello"}
]

for case in cases:
    try:
        result = split_document(case)
        print("SUCCESS:", result)
    except Exception as error:
        print("ERROR:", type(error).__name__, "-", error)