from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import math
import requests
import os 
from typing import Any



load_dotenv()

## If you have Groq API key and want to use Groq models, uncomment the line below and comment the Gemini LLM initialization

# llm = ChatGroq(model="llama-3.3-70b-versatile")

# LLM 
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7
)



# Tools

search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"




@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=9MZO2JUBR7IFNTOI"
    r = requests.get(url)
    return r.json()



@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("WEATHERAPI_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the WEATHERAPI_KEY environment variable."
        )

    try:
        weather_url = "https://api.weatherapi.com/v1/current.json"

        weather_params = {
            "key": api_key,
            "q": location,
            "aqi": "no",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data: dict[str, Any] = weather_response.json()

        location_data = weather_data["location"]
        current_data = weather_data["current"]

        resolved_name = location_data.get("name", location)
        region = location_data.get("region", "")
        country = location_data.get("country", "")

        temperature = current_data["temp_c"]
        feels_like = current_data["feelslike_c"]
        humidity = current_data["humidity"]
        pressure = current_data["pressure_mb"]
        description = current_data["condition"]["text"]
        wind_kph = current_data.get("wind_kph", "N/A")
        visibility_km = current_data.get("vis_km", "N/A")

        location_parts = [resolved_name]

        if region and region != resolved_name:
            location_parts.append(region)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_kph} km/h\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."

    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"
        error_code = None
        error_message = None

        if error.response is not None:
            try:
                error_info = error.response.json().get("error", {})
                error_code = error_info.get("code")
                error_message = error_info.get("message")
            except ValueError:
                pass

        if error_code == 1006:
            return f"Could not find the location: {location}"

        if status_code in (401, 403) or error_code in (1002, 2006, 2007, 2008, 2009, 2010):
            if error_message:
                return f"WeatherAPI key error: {error_message}"
            return "The WeatherAPI key is invalid, disabled, or has exceeded its quota."

        if error_message:
            return f"Weather API returned an error ({status_code}): {error_message}"

        return f"Weather API returned an HTTP error: {status_code}"

    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"

    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"
    


# Make tool list
tools = [search_tool,calculator, get_stock_price,get_current_weather]

# Make the LLM tool-aware
llm_with_tools = llm.bind_tools(tools)




# State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]



# Nodes 1
def chat_node(state: ChatState):
    #take user query from state
    messages = state['messages']
    # send to llm
    response = llm_with_tools.invoke(messages)
    # response store state
    return {'messages': [response]}

# Nodes 2 - tool node
tool_node = ToolNode(tools)



# Checkpointer
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)



# graph
graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpoint)



# Helper functions for Streamlit frontend
def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)


def extract_text(content: Any) -> str:
    """Extract readable plain text from a message or message content (handles str, None, and content blocks)."""
    if isinstance(content, BaseMessage):
        content = content.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)