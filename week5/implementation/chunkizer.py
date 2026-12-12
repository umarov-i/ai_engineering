import os
import glob
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document

#embedding = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
db_name = str(Path(__file__).parent.parent / 'vector_db')
knowledge_base = str(Path(__file__).parent.parent / 'knowledge-base')
load_dotenv(override=True)
embedding = OpenAIEmbeddings(model='text-embedding-3-large')

def fetch_docs():
    directories = glob.glob(str(Path(knowledge_base) / '*'))
    docs = []
    for directory in directories:
        doc_type = os.path.basename(directory)
        loader = DirectoryLoader(directory, glob='**/*.md', loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        directory_docs = loader.load()
        for doc in directory_docs:
            doc.metadata['doc_type'] = doc_type
            docs.append(doc)

    return docs

def chunkizer(docs):
    #splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    splitter = MarkdownTextSplitter()
    chunks = splitter.split_documents(docs)
    return chunks

def embeddizer(chunks):
    if os.path.exists(db_name):
        Chroma(persist_directory=db_name, embedding_function=embedding).delete_collection()

    vectorstore = Chroma.from_documents(persist_directory=db_name, embedding=embedding, documents=chunks)
    return vectorstore

if __name__ == '__main__':
    docs = fetch_docs()
    chunks = chunkizer(docs)
    embeddings = embeddizer(chunks)
    print('done')