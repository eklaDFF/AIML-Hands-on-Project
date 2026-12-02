import os
from dotenv import load_dotenv

from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# LangSmith Tracking
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TACING_V2'] = 'true'
os.environ['LANGCHAIN_PROJECT'] = os.getenv('LANGCHAIN_PROJECT')

# Prompt Template
prompt = ChatPromptTemplate([
    ("system", "You are a helpful assistant. Please respond to the question asked"),
    ("user", "Question:{question}")
])

# Streamlit Framework
st.title("Langchain Demo with LLAMA3 model")
input_text = st.text_input("What question you have in mind ?")

# Ollama llama3 model
llm = Ollama(model='llama3')
output = StrOutputParser()
chain = prompt|llm|output

if input_text:
    st.write(chain.invoke({"question": input_text}))