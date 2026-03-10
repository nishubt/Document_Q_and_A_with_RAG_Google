from chromadb import EmbeddingFunction, Documents
from google.api_core import retry
from google.genai import errors
from google.genai import types
from ModelClient import ModelClient

is_retriable = lambda e: (isinstance(e, errors.APIError) and e.code in {429, 503})

modelClient = ModelClient()
client = modelClient.get_client()

class GeminiEmbeddingFunction(EmbeddingFunction):
        document_mode = True

        @retry.Retry(predicate=is_retriable)
        def __call__(self, input: Documents):
                if self.document_mode:
                        embedding_task = "retrieval_document"
                else:
                        embedding_task = "retrieval_query"

                response = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=input,
                        config=types.EmbedContentConfig(
                                task_type=embedding_task
                        )
                )
                return [e.values for e in response.embeddings]






