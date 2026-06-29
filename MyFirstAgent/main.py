# This is a sample Python script.

# Press Mayús+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
import os
#import dotenv
#dotenv.load_dotenv()

from dotenv import load_dotenv
load_dotenv()

def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')
urls = [
    "https://www.nutmeg.com/nutmegonomics/our-2025-investment-outlook",
    "https://www.nutmeg.com/nutmegonomics/nutmeg-investor-update-december-2024",
    "https://www.nutmeg.com/nutmegonomics/nutmeg-investor-update-november-2024",
    "https://www.nutmeg.com/nutmegonomics/nutmeg-investor-update-october-2024"
]
#from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

# Split
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=500, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

#import google.generativeai as genai # SC: por expirar soporte, se reemplazó
#genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

from google import genai
client = genai.Client()
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

from langchain_google_genai import GoogleGenerativeAIEmbeddings

#embd = GoogleGenerativeAIEmbeddings(
#    model="models/embedding-001",
#)
embd = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)
vectorstore = Chroma.from_documents(
     documents=doc_splits,
     collection_name="rag-chroma",
     embedding=embd,
)
retriever = vectorstore.as_retriever()
question = "what's your thought on apple stock?"
#docs = retriever.get_relevant_documents(question) # deprecado se tuvo q reemplazar
docs = retriever.invoke(question)
#docs[-1].page_content
## detailed information was released by the Office for Budget Responsibility....

from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model='gpt-4o-mini', temperature=0.2)

# See PyCharm help at https://www.jetbrains.com/help/pycharm/

#STEP 4: CREANDO EL QUERY ROUTE
#-------------------------------------------------------------
from pydantic import BaseModel, Field
from typing import Literal

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "web_search"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )

structured_llm_router = llm.with_structured_output(RouteQuery)

# Prompt
ROUTER_PROMPT = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to 2025, new year investment outlook by nutmeg.
Use the vectorstore for questions on these topics. Otherwise, use web-search."""

from langchain_core.prompts import ChatPromptTemplate
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", ROUTER_PROMPT),
        ("human", "{question}"),
    ]
)

question_router = route_prompt | structured_llm_router

# question_router.invoke({"question": "What are the new 2025 investment?"})
## RouteQuery(datasource='vectorstore')

# question_router.invoke({"question": "What are the new llm we have?"})
## RouteQuery(datasource='web_search')

#STEP 5 EVALUANDO LA RESPUESTA
#---------------------------------------------------------------------------------------------------------------------
# Retrieving
question = "what's your thought on apple stock?"
#docs = retriever.get_relevant_documents(question)
docs = retriever.invoke(question)
doc_txt = docs[-1].page_content

# Scoring Class
class GradeDocuments(BaseModel):
    """Binary Score Yes and No for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

structured_llm_grader = llm.with_structured_output(GradeDocuments)

BINARY_PROMPT = """You are a grader assessing relevance of a retrieved document to a user question. \n
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
    It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", BINARY_PROMPT),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

scorer = grade_prompt | structured_llm_grader

#Scoring
scorer.invoke({"question": question, "document": doc_txt})

##GradeDocuments(binary_score='yes')