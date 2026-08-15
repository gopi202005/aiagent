import os
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient
from supabase import create_client
from rag import load_documents, search_knowledge_base

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

app = Flask(__name__)
CORS(app, resources={r"/chat": {"origins": "*"}}, supports_credentials=False)

load_documents()

SYSTEM_PROMPT = "You are a helpful assistant. For simple greetings like hello or hi, just respond normally without using any tools. Only use search_knowledge_base when the user specifically asks about the business, its services, pricing, or policies. Use get_current_time only for exact date/time questions. Use search_web only for current events or general topics not covered by the knowledge base."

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
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the business's own internal knowledge base for company-specific information, FAQs, pricing, or policies",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in the knowledge base"
                    }
                },
                "required": ["query"]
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

def load_history(session_id):
    result = supabase.table("conversations").select("*").eq("session_id", session_id).order("created_at").execute()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for row in result.data:
        messages.append({"role": row["role"], "content": row["content"]})
    return messages

def save_message(session_id, role, content):
    supabase.table("conversations").insert({
        "session_id": session_id,
        "role": role,
        "content": content
    }).execute()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    session_id = request.json.get("session_id", "default")
    user_timezone = request.json.get("timezone", "UTC")

    history = load_history(session_id)
    history.append({"role": "user", "content": user_message})
    save_message(session_id, "user", user_message)

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=history,
            tools=tools,
            tool_choice="auto",
            temperature=0,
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
                elif func_name == "search_knowledge_base":
                    result = search_knowledge_base(args["query"])
                else:
                    result = "Unknown tool."

                history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

            second_response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=history,
            )
            reply = second_response.choices[0].message.content
        else:
            reply = msg.content

    except Exception as e:
        print(f"Error during model call: {e}")
        reply = "Sorry, I had trouble processing that. Could you rephrase your question?"

    save_message(session_id, "assistant", reply)

    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)