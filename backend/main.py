import os
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document

app = FastAPI(title="AI Document Assistant API")

# Enable CORS for the Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store the vector store and QA chain in memory
# For a production app, you'd manage state better or persist to disk properly per-user.
vector_store = None
qa_chain = None

# Initialize embeddings and LLM
# Using HuggingFace for fast, local embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# Using Ollama with llama3 for the generation
llm = Ollama(model="llama3")

system_prompt = (
    "You are a helpful AI assistant. "
    "You will be provided with some retrieved context from an uploaded document. "
    "Read the user's latest question carefully. "
    "If the retrieved context contains the answer to the user's latest question, use it to answer. "
    "If the retrieved context does NOT contain the answer, completely ignore the context and use your general knowledge to answer the question. "
    "Keep your answers concise and helpful."
    "\n\n"
    "--- RETRIEVED CONTEXT --- \n"
    "{context}\n"
    "-------------------------"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store, qa_chain
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    try:
        # Read the file content
        content = await file.read()
        
        # Extract text using PyMuPDF
        text = ""
        with fitz.open(stream=content, filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
                
        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from the PDF.")
            
        # Create documents
        documents = [Document(page_content=text)]
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        
        # Create vector store
        vector_store = FAISS.from_documents(splits, embeddings)
        
        # Create QA chain
        retriever = vector_store.as_retriever()
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
            
        from operator import itemgetter
            
        qa_chain = (
            {
                "context": itemgetter("input") | retriever | format_docs, 
                "input": itemgetter("input"),
                "chat_history": itemgetter("chat_history")
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return {"message": f"Successfully processed {file.filename}. Ready for questions!"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    global qa_chain
    
    if qa_chain is None:
        raise HTTPException(status_code=400, detail="No document uploaded. Please upload a PDF first.")
        
    try:
        from langchain_core.messages import HumanMessage, AIMessage
        
        chat_history = []
        for msg in request.history:
            if msg["role"] == "user":
                chat_history.append(HumanMessage(content=msg["content"]))
            else:
                chat_history.append(AIMessage(content=msg["content"]))
                
        response = qa_chain.invoke({
            "input": request.question,
            "chat_history": chat_history
        })
        return {"answer": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

