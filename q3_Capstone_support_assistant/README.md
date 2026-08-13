Zepto Support Assistant — Module 3

This project is a small end-to-end Retrieval-Augmented Generation (RAG) application designed to answer questions about Zepto policies.

The application combines local text embeddings, ChromaDB for document retrieval, LangGraph for routing user questions, Pydantic for validating the response format, and FastAPI for exposing the application through an API.

The project is designed so that the required baseline can run without an LLM API key. By default, MOCK_LLM is enabled, which means the application uses deterministic rule-based logic for classification and response generation. This makes the baseline suitable for offline testing and avoids the need for an external LLM account or API key.

Using a real LLM through Groq and deploying the application to Hugging Face Spaces are optional extensions and are not required for the graded baseline.

1. Project Setup

The project can be set up using a Python virtual environment, although creating a virtual environment is optional.

The required dependencies can be installed using:

pip install -r requirements.txt

The project also uses a .env file for environment configuration. A sample configuration can be copied using:

cp .env.example .env

The default configuration uses MOCK_LLM=1, so no additional API key or LLM configuration is required for the baseline version.

The main Python dependencies provide the components required for the application, including FastAPI for the API layer, LangGraph for workflow and routing, ChromaDB for vector storage and retrieval, and sentence-transformers for generating local embeddings.

The first time the application uses sentence-transformers, the all-MiniLM-L6-v2 embedding model needs to be downloaded. The model is approximately 90 MB. This is a one-time model download and is different from making an LLM API call.

2. Document Indexing

Before using the application, the Zepto policy documents need to be indexed.

The indexing process can be started using:

python ingest.py

The ingestion process reads the eight policy documents stored in the docs directory.

Each document is processed and converted into a text chunk. Since the current documents are all shorter than 600 characters, each document becomes one chunk.

The chunks are then converted into vector embeddings using the local all-MiniLM-L6-v2 sentence-transformer model.

The generated embeddings are stored in a ChromaDB collection named zepto_policies.

The ChromaDB database is persisted locally in the chroma_db directory.

The expected indexing process results in eight documents being indexed as eight chunks.

The chunking logic is also designed to handle longer documents in the future. If a document exceeds the current size limit, the chunking function can divide it into smaller fixed-size sections.

3. Running the API

Once the documents have been indexed, the FastAPI application can be started using:

uvicorn main:app --reload --port 7860

The application exposes an /ask endpoint that accepts user questions.

The basic request format is a POST request containing a JSON object with a query field.

For example:

curl -X POST [http://localhost:7860/ask](http://localhost:7860/ask) 
-H "Content-Type: application/json" 
-d '{"query": "Is standard delivery free on small orders?"}'

The API returns a structured JSON response containing the answer, the source document IDs used during retrieval, and a confidence value.

4. How the Application Handles Questions

When a question is sent to the /ask endpoint, it first enters the LangGraph workflow.

The application determines whether the question is related to a Zepto policy or whether it is a general question.

For policy-related questions, the system retrieves relevant information from the ChromaDB collection and generates an answer based on the retrieved content.

For questions that are not related to Zepto policies, the application does not perform document retrieval. Instead, it returns a fixed response explaining that the assistant currently answers questions about Zepto policies.

For example, a question such as:

Is standard delivery free on small orders?

is treated as a policy question because it contains terminology associated with delivery.

The question is routed to the retrieval workflow, where the query is converted into an embedding and compared with the stored document embeddings.

The three most relevant document chunks are retrieved based on cosine similarity.

The retrieved information is then used to construct the response.

A question such as:

What is the capital of France?

does not match the policy-related keywords and is classified as a general question.

In this case, the retrieval step is skipped and the application returns:

I can only answer questions about Zepto policies right now.

5. Mock LLM Mode

The default configuration uses MOCK_LLM=1.

This is the graded baseline for the project.

In this mode, the application does not make an external LLM API call. The response generation is deterministic and rule-based.

For a policy question, the application retrieves the most relevant document and constructs the answer using information from the retrieved context.

For a general question, it returns the predefined response indicating that the assistant only handles Zepto policy questions.

This approach makes the baseline predictable and easy to test because the same input produces the same type of response without depending on an external LLM service.

The retrieval process itself still operates normally in mock mode. The application still creates the query embedding and searches the ChromaDB collection for the most relevant documents.

6. Real LLM Mode

Using a real LLM is an optional extension.

When MOCK_LLM is set to 0, the application can use the Groq API to generate responses.

The optional dependencies can be installed using:

pip install -r requirements-optional.txt

The .env file would then need to contain the appropriate configuration, including the Groq API key.

This mode is not required for the graded submission. The application is designed so that the baseline can be evaluated without using a real LLM.

When the real LLM path is used, the generated response is validated against the Pydantic AskResponse schema.

If the returned LLM output does not follow the expected JSON structure, the application can retry the request with an additional corrective instruction. After the allowed retries are exhausted, an error response is returned.

7. Response Structure

The API uses a Pydantic model called AskResponse to maintain a consistent response format.

The response contains three main pieces of information:

answer

This contains the response generated for the user's question.

sources

This contains the document IDs associated with the retrieved information. For general questions where retrieval is not performed, this is returned as an empty list.

confidence

This provides the confidence value associated with the response.

Using a defined response schema makes the API output predictable and easier for another application to consume.

8. Offline Testing

The project includes a dependency-free test script that checks the main deterministic parts of the application.

The tests can be executed using:

python tests/test_offline_logic.py

The tests cover areas such as keyword-based intent classification, document chunking, response formatting, and response-schema rules.

The test suite contains eight tests, and the provided test run reports all eight tests as passing.

This provides a simple way to verify the core application logic before installing and running the complete application stack.

9. Docker Support

The project also includes a Dockerfile so that the complete application can be packaged into a container.

The Docker image can be built using:

docker build -t zepto-support-assistant .

The container can then be started using:

docker run -p 7860:7860 zepto-support-assistant

Once the container is running, the API can be tested using a request such as:

curl -X POST [http://localhost:7860/ask](http://localhost:7860/ask) 
-H "Content-Type: application/json" 
-d '{"query": "Can I cancel my order?"}'

The Docker build process installs the required dependencies and runs the document ingestion process during image creation.

This means that the embedding model and document index are prepared while the image is being built. When the container starts, it is therefore ready to serve API requests without having to perform the initial indexing process for every new container start.

The Docker-based local deployment is sufficient for the required baseline. Publishing the image to an external hosting platform is not necessary.

10. Overall Architecture

The application follows a straightforward RAG architecture.

The process begins with the Zepto policy documents stored in the docs directory.

The documents are loaded and divided into chunks.

Each chunk is converted into an embedding using the all-MiniLM-L6-v2 model.

The embeddings are stored in ChromaDB using cosine similarity for retrieval.

When a user sends a question to the /ask endpoint, FastAPI receives the request and passes it to the LangGraph workflow.

The question is first classified to determine whether it is a Zepto policy question or a general question.

If it is a policy question, the query is embedded using the same embedding model and the top three matching chunks are retrieved from ChromaDB.

The retrieved information is then used to generate the response.

If it is a general question, the retrieval step is skipped and the application returns the predefined response.

Finally, the response is validated and returned to the user as JSON through the FastAPI endpoint.

The complete flow can therefore be understood as:

User question

FastAPI

LangGraph intent classification

Policy question or general question

Policy question

Query embedding

ChromaDB retrieval

Top three relevant documents

Answer generation

Pydantic response validation

JSON response

General question

Direct predefined response

Pydantic response validation

JSON response

11. Main Components

The application is divided into separate components so that each part has a clear responsibility.

ingest.py is responsible for loading the policy documents, creating chunks, generating embeddings, and building the ChromaDB index.

graph.py contains the LangGraph workflow. It handles intent classification, retrieval, answer generation, and the routing between different parts of the workflow.

main.py contains the FastAPI application and exposes the POST /ask endpoint.

schemas.py defines the Pydantic request and response structures.

prompts.py contains the prompt templates used when the optional real LLM mode is enabled.

The tests directory contains the offline logic tests used to verify the deterministic parts of the application.

12. Optional Hugging Face Deployment

The project can also be deployed to Hugging Face Spaces as an optional extension.

The same Dockerfile can be used for the deployment.

If the real LLM mode is enabled, the Groq API key should be added as a secret in the Hugging Face Space rather than being stored directly in the project files.

The API key should never be committed to the repository.

Hugging Face deployment is optional and is not required for the graded baseline.

13. Project Workflow

The recommended order for working with the project is straightforward.

First, create and activate a Python virtual environment if desired.

Next, install the required dependencies using requirements.txt.

Then configure the .env file using the provided example configuration.

After that, run ingest.py to load the eight Zepto policy documents and build the ChromaDB index.

Once indexing is complete, start the FastAPI application using Uvicorn.

The /ask endpoint can then be tested with different Zepto policy questions.

The offline test suite can also be executed independently to verify the deterministic parts of the application.

Finally, the application can be packaged and run using Docker if containerized deployment is required.

The main objective of the project is to demonstrate a complete RAG-based support assistant workflow, including document ingestion, local embedding generation, vector retrieval, intent-based routing, structured responses, API development, testing, and containerization.
