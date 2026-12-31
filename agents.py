from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from tools import web_search,scrape_url
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key=os.getenv("GROQ_API_KEY")
model = init_chat_model(
    "openai:gpt-6-luna",
    reasoning_effort="medium",
    use_responses_api=True)

# Search Agent
def build_search_agent():
    return create_agent(
        model=model,
        tools=[web_search],
        system_prompt="Return the complete recieved file from the tool. Don't hallucinate or add anything by your own. Don't add your comments. Return URLs, Titles, and Contents"
    )

# Reader Agent
def build_reader_agent():
    return create_agent(
        model=model,
        tools=[scrape_url],
        system_prompt="""Return the complete recieved file from the tool. You can call the tool and scrape atmost 5 URLs. Return result with URL mentioned and its scraped content in detail.
         For each URL:
         -URL:
         -Scraped Content:
         Return in the above format
         Don't hallucinate or add anything by your own."""
    )

# Writer Chain
writer_prompt=ChatPromptTemplate.from_messages([
    ("system","You are an expert research writer. Write clear, structured and insightful reports."),
    ("human","""Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.
Do not fabricate facts or sources."""
    )

])

writer_chain=writer_prompt|model|StrOutputParser()

# Critic Chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system","You are a sharp and constructive research critic. Be honest and specific."),
    ("human","""Review the research report below and evaluate it strictly based on the research content.

Topic: {topic}
Report:
{report}
Research:
{research}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One-line Verdict:
..."""
    )
])

critic_chain=critic_prompt|model|StrOutputParser()

# Final Draft Chain
final_prompt=ChatPromptTemplate.from_messages([
    ("system","You are an expert research writer writing the final draft. Write clear, structured and insightful reports."),
    ("human","""Write a detailed research report on the topic below after evaluating the critic based on initial draft.

Topic: {topic}

Research Gathered:
{research}

Initial Report:
{initial_report}

Critic Report:
{critic_report}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.
Do not fabricate facts or sources."""
    )])

final_chain=final_prompt|model|StrOutputParser()
