# Document Q&A with RAG (Google)

A question-answering system that uses Retrieval-Augmented Generation (RAG) with Google's Gemini AI to answer questions based on provided documents.

Inspired by this https://www.kaggle.com/code/markishere/day-2-document-q-a-with-rag

## Overview

This project implements a RAG pipeline that:
1. **Embeds documents** using Google's Gemini embedding model
2. **Stores embeddings** in ChromaDB (vector database)
3. **Retrieves relevant passages** when a question is asked
4. **Generates answers** using Google's Gemini LLM with retrieved context

## Features

- Vector-based semantic search using Gemini embeddings
- Question answering with context from document retrieval
- ChromaDB integration for efficient vector storage and retrieval
- Google Gemini 2.5 Flash model for fast, accurate responses
- Singleton pattern for API client management

## Prerequisites

- Python 3.12 or higher
- Google API Key (for Gemini API access)

## Installation

1. **Clone or download this project**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or using the pyproject.toml:
   ```bash
   pip install -e .
   ```

3. **Set up environment variables**:
   - Create a `.env` file in the project root
   - Add your Google API key:
     ```
     GOOGLE_API_KEY=your_api_key_here
     ```

## Project Structure

- `main.py` - Main application demonstrating the RAG workflow
- `ModelClient.py` - Singleton class managing Google Gemini client
- `GeminiEmbeddingFunction.py` - Custom embedding function for ChromaDB using Gemini embeddings
- `DOCUMENTS.py` - Sample documents about Google Car features
- `pyproject.toml` - Project metadata and dependencies
- `requirements.txt` - Python package dependencies

## How It Works

1. **Document Embedding**: Documents are converted to embeddings using the Gemini embedding model
2. **Vector Storage**: Embeddings are stored in a ChromaDB collection
3. **Query Processing**: User questions are embedded using the same model
4. **Retrieval**: ChromaDB retrieves the most relevant document passage based on similarity
5. **Answer Generation**: The retrieved passage is provided as context to Gemini 2.5 Flash, which generates a natural, conversational answer

## Usage

Run the application:
```bash
python main.py
```

The script will:
- Load sample documents about Google Car features
- Ask a sample question: "How do you use the touchscreen to play music?"
- Retrieve the most relevant passage from the documents
- Generate and print a natural language answer

### Custom Questions

To ask a different question, modify the `query` variable in `main.py`:
```python
query = "Your question here"
```

## Dependencies

Key libraries:
- `google-genai` - Google Gemini API client
- `chromadb` - Vector database for embeddings
- `langchain` - LLM framework utilities
- `sentence-transformers` - Transformer models for NLP
- `transformers` - Hugging Face transformers library

See `requirements.txt` for a complete list.

## API Models Used

- **Embedding Model**: `gemini-embedding-001` - For converting text to embeddings
- **Generation Model**: `gemini-2.5-flash` - For generating answers based on context

## Configuration

The application uses:
- ChromaDB collection name: `googlecardb`
- Query/Document mode toggling for appropriate embedding task types
- Automatic retry handling for API rate limiting

## Future Enhancements

- Support for multiple documents upload
- User interface for interactive Q&A
- Support for different embedding models
- Batch processing of multiple questions
- Persistent database storage

## License

Specify your license here (e.g., MIT, Apache 2.0, etc.)

## Support

For issues or questions, please refer to:
- [Google Gemini API Documentation](https://ai.google.dev/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
