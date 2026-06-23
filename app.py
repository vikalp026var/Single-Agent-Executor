import os
import certifi
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub
from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


@tool
def get_weather_data(city: str) -> str:
    """Get the weather data for a given city."""
    url = (
        "https://api.weatherstack.com/current"
        f"?access_key={WEATHERSTACK_API_KEY}&query={city}"
    )

    response = requests.get(url, timeout=30)
    data = response.json()

    if "current" in data:
        temp = data["current"]["temperature"]
        desc = data["current"]["weather_descriptions"][0]
        return f"The current weather in {city} is {temp}°C and {desc}"

    return f"Sorry, I couldn't find the weather data for {city}"


@st.cache_resource
def create_agent_executor():
    search_tool = TavilySearchResults(max_results=2, timeout=30)

    tools = [search_tool, get_weather_data]

    prompt = hub.pull("hwchase17/react")

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,
        api_key=OPENAI_API_KEY,
    )

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt,
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
    )


st.set_page_config(
    page_title="LangChain ReAct Agent",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 LangChain ReAct Agent")
st.write("Ask anything. The agent can use Tavily search and Weatherstack weather tool.")

with st.sidebar:
    st.header("Settings")
    st.write("Model: `gpt-3.5-turbo`")
    st.write("Temperature: `0`")
    st.write("Tools:")
    st.write("- Tavily Search")
    st.write("- Weatherstack Weather")

    if not OPENAI_API_KEY:
        st.error("OPENAI_API_KEY missing")

    if not TAVILY_API_KEY:
        st.error("TAVILY_API_KEY missing")

    if not WEATHERSTACK_API_KEY:
        st.warning("WEATHERSTACK_API_KEY missing")


user_input = st.text_input(
    "Enter your question",
    placeholder="Example: What is the capital of India?",
)

run_button = st.button("Run Agent")

if run_button:
    if not user_input.strip():
        st.warning("Please enter a question.")
    elif not OPENAI_API_KEY:
        st.error("Please add OPENAI_API_KEY in your .env file.")
    else:
        agent_executor = create_agent_executor()

        with st.spinner("Agent is thinking..."):
            try:
                response = agent_executor.invoke({"input": user_input})
                st.subheader("Answer")
                st.success(response["output"])

            except Exception as e:
                st.error("Something went wrong.")
                st.exception(e)