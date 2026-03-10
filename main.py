import chromadb

from DOCUMENTS import DOCUMENT1,DOCUMENT2 ,DOCUMENT3
from GeminiEmbeddingFunction import GeminiEmbeddingFunction
from ModelClient import ModelClient

documents = [DOCUMENT1,DOCUMENT2,DOCUMENT3]
modelClient = ModelClient()
client = modelClient.get_client()

DB_NAME  = "googlecardb"

embed_fn  = GeminiEmbeddingFunction()
embed_fn.document_mode = True

chroma_client = chromadb.Client()
db = chroma_client.get_or_create_collection(name=DB_NAME,embedding_function=embed_fn)

db.add(documents=documents, ids=[str(i)  for i in range(len(documents))])

db.count()

embed_fn.document_mode = False

query = "How do you use the touchscreen to play music?"

result = db.query(query_texts=[query], n_results=1)
[all_passages] = result['documents']
print(all_passages[0])

query_oneline = query.replace("\n"," ")

prompt = f"""You are a helpful and informative bot that answers questions using text from the reference passage included below. 
Be sure to respond in a complete sentence, being comprehensive, including all relevant background information. 
However, you are talking to a non-technical audience, so be sure to break down complicated concepts and 
strike a friendly and converstional tone. If the passage is irrelevant to the answer, you may ignore it.

QUESTION: {query_oneline}
"""

for passage in all_passages:
    passage_oneline = passage.replace("\n"," ")
    prompt+=f"PASSAGE: {passage_oneline}\n"

print(prompt)

answer = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

print("ANSWER::"+answer.text)











