import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_agent(user_input, history):
    history.append({"role": "user", "content": user_input})
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=history,
        temperature=0.7,
    )
    
    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    return reply

def main():
    history = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
    print("AI Agent ready. Type 'exit' to quit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        reply = ask_agent(user_input, history)
        print(f"Agent: {reply}\n")

if __name__ == "__main__":
    main()