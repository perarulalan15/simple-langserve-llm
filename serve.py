from fastapi import FastAPI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langserve import add_routes

import os
from dotenv import load_dotenv
load_dotenv()   

groq_api_key=os.getenv("GROQ_API_KEY")

model = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)

# 1. create prompt template

system_template = "translates the following into {target_language}:"
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_template),
        ("user", "{text}"),
    ]
)

parser = StrOutputParser()

chain = prompt_template | model | parser


app = FastAPI(
    title="LangServe Groq LLM Example",
    description="An example LangServe app using Groq LLM",
    version="0.1.0",
)

add_routes(app, chain,path="/chain")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000)