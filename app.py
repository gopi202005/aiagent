import os
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

app = Flask(__name__)

today = datetime.now().strftime("%B %d, %Y")

history = [
    {"role": "system", "content": f"You are a helpful assistant. Today's date is {today}. Use the search_web tool whenever the user asks about current events, recent news, or anything you might not know due to your training cutoff."}
]

# Define the tool the model can call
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
    }
]

def search_web(query):
    result = tavily.search(query=query, search_depth="basic")
    # Return top 3 results as text
    snippets = []
    for r in result.get("results", [])[:3]:
        snippets.append(f"{r['title']}: {r['content']}")
    return "\n\n".join(snippets)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    history.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=history,
        tools=tools,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    # If the model wants to call the search tool
    if msg.tool_calls:
        history.append(msg)
        for tool_call in msg.tool_calls:
            args = json.loads(tool_call.function.arguments)
            search_result = search_web(args["query"])

            history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": search_result
            })

        # Get final answer after tool results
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