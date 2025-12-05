from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from config import Config

def get_llm_model():
    """
    Initializes and returns the LLM model instance.
    """
    return ChatOllama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_HOST,
        temperature=0.4,
    )

def chat_with_llm(prompt):
    """
    Sends a prompt to the LLM and returns the response along with token usage info.
    """
    llm = get_llm_model()
    response = llm.generate([[HumanMessage(content=prompt)]])
    
    # Extract the generated text
    text_output = response.generations[0][0].text
    
    # Extract token usage info (if available)
    usage = response.generations[0][0].message.usage_metadata
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    total_tokens = usage.get("total_tokens", input_tokens + output_tokens)

    # Print token usage info
    print(f"Input Tokens: {input_tokens}, Output Tokens: {output_tokens}, Total Tokens: {total_tokens}")

    return text_output

# if __name__ == "__main__":
#     llm = get_llm_model()
    
#     prompt = "Hello, how are you?"
#     response = chat_with_llm(llm, prompt)
#     print("LLM Response:", response)