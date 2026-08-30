from langchain_huggingface import HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# Hugging Face model - runs locally
model = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

chat_history = [
    SystemMessage(content="You are a helpful AI assistant. Follow the user's instructions exactly. Be concise and relevant. Only provide what is asked for.")
]

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    result = model.invoke(user_input)

    chat_history.append(AIMessage(content=result))

    print("AI:", result)

print(chat_history)
