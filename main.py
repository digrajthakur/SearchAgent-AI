from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response"""

    answer: str = Field(
        description="The agent's answer to the query"
    )

    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used to generate the answer"
    )


# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Search tool
tools = [TavilySearch()]

# Create agent
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse
)


def main():
    print("Hello from SearchAgent-AI!")

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Search for 3 job postings for an AI Engineer "
                        "using LangChain in the Bay Area on LinkedIn "
                        "and list their details."
                    )
                )
            ]
        }
    )

    print("\nRESULT:\n")

    # structured output
    print(result["structured_response"])


if __name__ == "__main__":
    main()