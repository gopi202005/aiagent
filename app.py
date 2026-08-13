import os
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

app = Flask(__name__)
CORS(app)

history = [
    {"role": "system", "content": "You are a helpful assistant. Use the get_current_time tool for exact date/time questions, and the search_web tool for current events, news, or anything you might not know due to your training cutoff."}
]

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current, real-time, or recent information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in the visitor's own local timezone",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]

def search_web(query):
    result = tavily.search(query=query, search_depth="basic")
    snippets = []
    for r in result.get("results", [])[:3]:
        snippets.append(f"{r['title']}: {r['content']}")
    return "\n\n".join(snippets)

def get_current_time(tz_name="UTC"):
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
    now = datetime.now(tz)
    return now.strftime(f"%A, %B %d, %Y — %I:%M %p ({tz_name})")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    user_timezone = request.json.get("timezone", "UTC")
    history.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=history,
        tools=tools,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        history.append(msg)
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name == "search_web":
                result = search_web(args["query"])
            elif func_name == "get_current_time":
                result = get_current_time(user_timezone)
            else:
                result = "Unknown tool."

            history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

        second_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=history,
        )
        reply = second_response.choices[0].message.content
        history.append({"role": "assistant", "content": reply})
    else:
        reply = msg.content
        history.append({"role": "assistant", "content": reply})

    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)