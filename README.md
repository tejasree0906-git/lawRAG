# Indian Law Q&A Assistant using RAG and LLM, with Automated Testing and CI/CD

## Overview

LawRAG is a question-answering application designed
to answer questions about Indian laws using
Retrieval-Augmented Generation (RAG).

## Laws Covered

- Right to Information Act, 2005
- Consumer Protection Act, 2019
- Information Technology Act, 2000

## Project Architecture

The system follows three stages.

### 1. BUILD

- Extract text from official legal PDFs.
- Split text into smaller passages.
- Generate embeddings using a pretrained model.
- Store embeddings and metadata in ChromaDB.

### 2. ASK

- Accept a question from the user.
- Retrieve relevant legal passages.
- Combine the question with retrieved evidence.
- Generate an answer with source citations.
- Decline questions with insufficient evidence.

### 3. CHECK

- Evaluate retrieval accuracy.
- Verify citations and answer correctness.
- Test unsupported questions.
- Track experiments using MLflow.
- Automate tests using GitHub Actions.

## Project Status

Under development.