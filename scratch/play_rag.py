from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langsmith import Client

load_dotenv()

def text_extraction() -> str:
    reader = PdfReader("scratch/doc_1.pdf")

    full_text:str = "\n".join(page.extract_text() or "" for page in reader.pages)

    print(f"total pages in pdf: {len(reader.pages)}")

    print(f"total text in chracter: {len(full_text)}")

    return full_text


def embed():

    text:str = text_extraction()

    # Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    splits = text_splitter.create_documents([text])
    print(len(splits))

    #Embed
    vectorstore = Chroma.from_documents(documents=splits, 
                                    embedding=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2",
                                                                           output_dimensionality=1536))

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return retriever


client = Client()
prompt = client.pull_prompt("rlm/rag-prompt", dangerously_pull_public_prompt=True)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Post-processing
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

retriever = embed()

# Chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Question
response = rag_chain.invoke("In which college did he study?")
print(response)
