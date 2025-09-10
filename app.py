# app.py
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool

# Load .env file
load_dotenv()

# ------------------------------
# Define Response Schema
# ------------------------------
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# ------------------------------
# Initialize LLM + Parser
# ------------------------------
llm = ChatOpenAI(model="gpt-4o-mini")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Build prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         """You are a research assistant that helps generate a research paper.
         Wrap the output in this format ONLY:
         {format_instructions}
         """),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Tools & Agent
tools = [search_tool, wiki_tool]
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.set_page_config(page_title="AI Research Agent", page_icon="🧠")
st.title("🧠 AI Research Agent")
query = st.text_input("🔍 Enter your research topic:")

if st.button("Run Research") and query:
    with st.spinner("Researching... Please wait ⏳"):
        try:
            raw_response = agent_executor.invoke({"query": query})

            # Handle response safely
            output_text = raw_response.get("output") or raw_response.get("result") or str(raw_response)

            # Parse structured response
            structured_response = parser.parse(output_text)

            # Display results
            st.subheader("📌 Topic")
            st.write(structured_response.topic)

            st.subheader("📝 Summary")
            st.write(structured_response.summary)

            st.subheader("🔗 Sources")
            for src in structured_response.sources:
                st.write(f"- {src}")

            st.subheader("🛠️ Tools Used")
            st.write(", ".join(structured_response.tools_used))

        except Exception as e:
            st.error(f"⚠️ Error while processing: {e}")

    st.write(", ".join(structured_response.tools_used))
