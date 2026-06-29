import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# =========================
# Embeddings Model
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Vector Database (Chroma)
# =========================
db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embeddings
)

# Create retriever
retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

# =========================
# LLM (Gemini)
# =========================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

# =========================
# RAG Function
# =========================
def ask_question(question):
    try:
        # Retrieve relevant documents
        docs = retriever.invoke(question)

        # Build context from docs
        context = "\n\n".join(doc.page_content for doc in docs)

        # Collect unique sources
        sources = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown Source")
            filename = os.path.basename(source)

            if filename not in sources:
                sources.append(filename)

        # Prompt for LLM
        prompt = f"""
You are an Enterprise Financial Intelligence Assistant.

Answer the user's question using ONLY the provided context.

If the answer is found in multiple parts of the context,
combine them into one clear and complete response.

If the answer is not available in the context, reply:
"The uploaded documents do not contain this information."

Context:
{context}

Question:
{question}

Answer:
"""

        # Generate response
        response = llm.invoke(prompt)

        # Add sources
        citation_text = "\n\nSources:\n" + "\n".join(sources)
        final_answer = f"""
{response.content}

📄 Sources:
{', '.join(sources)}
"""

        # Save logs
        os.makedirs("logs", exist_ok=True)

        with open("logs/chat_log.txt", "a", encoding="utf-8") as f:
            f.write(f"Question: {question}\n")
            f.write(f"Answer: {final_answer}\n")
            f.write("-" * 60 + "\n")

        return final_answer

    except Exception as e:
        return f"AI service temporarily unavailable: {str(e)}"


# =========================
# CLI Test Mode
# =========================
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (type 'exit' to quit): ")

        if question.lower() == "exit":
            break

        answer = ask_question(question)

        print("\nAnswer:\n")
        print(answer)