import os
import glob
from dotenv import load_dotenv
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv(override=True)
model='gpt-6-luna'
db_name = str(Path(__file__).parent.parent / 'vector_db')
knowledge_base = str(Path(__file__).parent.parent / 'knowledge-base')
embedding = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')

def fetch_docs():
    folders = glob.glob(str(Path(knowledge_base) / '*'))
    docs = []
    for folder in folders:
        doc_type = os.path.basename(folder)
        loader = DirectoryLoader(folder, glob='**/*.md', loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata['doc_type'] = doc_type
            docs.append(doc)

    return docs

def chunkize(docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    return docs

def create_embeddings(chunks):
    if os.path.exists(db_name):
        Chroma(persist_directory=db_name, embedding_function=embedding).delete_collection()

    vectorstore = Chroma.from_documents(persist_directory=db_name, embedding=embedding, documents=chunks)
    return vectorstore

if __name__ == '__main__':
    docs = fetch_docs()
    chunks = chunkize(docs)
    create_embeddings(chunks)
    print("done")