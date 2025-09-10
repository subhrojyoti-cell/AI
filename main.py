from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool , wiki_tool
from ddgs import DDGS


# Load environment variables (API keys, etc.)
load_dotenv()

# Define response schema
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Define output parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Build the prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a research assistant that will help generate a research paper.
            Answer the query and use necessary tools.
            Wrap the output in this format and provide no other text:
            {format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())
tools=[search_tool, wiki_tool]
# Create the agent
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

# Create the executor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("what can i help you research?")
# ✅ FIXED: Pass input using the correct key
raw_response = agent_executor.invoke({"query": query})

print(raw_response)

# Get the raw text output from the agent
output_text = raw_response["output"]

# Parse it using the Pydantic parser
structured_response = parser.parse(output_text)

print(structured_response)
