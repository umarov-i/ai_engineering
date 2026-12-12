from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(override=True)
model='gpt-6-luna'
db_name = str(Path(__file__).parent.parent / 'vector_db')
#embedding = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
system_prompt_template = '''
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
'''
k=10
embedding = OpenAIEmbeddings(model='text-embedding-3-large')


vectorstore = Chroma(persist_directory=db_name, embedding_function=embedding)
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(model_name=model, reasoning_effort='none')

def fetch_context(question):
    return retriever.invoke(question, k=k)

def combine(question, history):
    prior = '\n\n'.join(m['content'] for m in history if m['role'] == 'user')
    return prior + '\n' + question

def chat_gpt(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    combined = combine(question, history)
    docs = fetch_context(combined)
    context = '\n\n'.join(doc.page_content for doc in docs)
    system_prompt = system_prompt_template.format(context=context)
    messages = [SystemMessage(system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(question))
    response = llm.invoke(messages)
    return response.content, docs