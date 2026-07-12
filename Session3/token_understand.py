import os, json, math, time, random
import requests
from dotenv import load_dotenv
import tiktoken

load_dotenv()

API_KEY = os.environ.get("OPENROUTER_API_KEY")
assert API_KEY, "Set OPENROUTER_API_KEY in your .env or shell before running."
print("API key loaded:", API_KEY[:10] + "..." + API_KEY[-4:])

BASE_URL = "https://openrouter.ai/api/v1"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "HTTP-Referer": "https://iitb.ac.in/agentic-ai",
    "X-Title": "Agentic AI L2 Hands-On",
}

# FREE_MODEL    = "meta-llama/llama-3.2-3b-instruct:free"  # everyday cells
# FREE_MODEL    = "qwen/qwen3-8b:free"                       # everyday cells
FREE_MODEL    = "openrouter/free"                       # everyday cells
LOGPROB_MODEL = "openai/gpt-4o-mini"                     # 💰 returns top_logprobs reliably
BASE_MODEL    = "meta-llama/llama-3.1-405b"              # 💰 a TRUE base model
# BASE_MODEL = "meta-llama/llama-3.1-8b-instruct"

PRICE_PER_MTOK = 3.00   # $ per million input tokens (frontier-model ballpark)


def token_test():
    words = ["the", "hello", "unhappiness", "internationalization", "ChatGPT", "Bhubaneswar", "civilization"]
    print("Tokenization under encoding 'cl100k_base':")
    for word in words:
        encoder = tiktoken.get_encoding("cl100k_base")
        pieces = [encoder.decode([token]) for token in encoder.encode(word)]   
        print(f"{word:>22} -> {len(pieces)} token(s): {pieces}")
    print("Tokenization under encoding 'o200k_base':")
    for word in words:
        encoder = tiktoken.get_encoding("o200k_base")
        pieces = [encoder.decode([token]) for token in encoder.encode(word)]   
        print(f"{word:>22} -> {len(pieces)} token(s): {pieces}")
    word = "strawberry"
    encoder = tiktoken.get_encoding("cl100k_base")
    pieces = [encoder.decode([token]) for token in encoder.encode(word)]
    print(f"What we see: {list(word)}")
    print(f"What LLM see: {pieces}")

def token_language_test():
    english = "Artificial intelligence is transforming the world."
    hindi   = "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।"
    for label, s in [("English", english), ("Hindi", hindi)]:
        encoder = tiktoken.get_encoding("cl100k_base")
        tokens = encoder.encode(s)
        print(f"{label:>8} -> {len(tokens)} tokens for {len(s)} characters ({len(tokens)/len(s):.2f} tokens per character)")

def token_price_estimate():
    doc = "This agreement is made between the parties hereto... " * 2000  # a fat contract
    encoder = tiktoken.get_encoding("cl100k_base")
    n_tokens = len(encoder.encode(doc))
    price = (n_tokens / 1_000_000) * PRICE_PER_MTOK
    print(f"Estimated price for {n_tokens} tokens: ${price:.4f}")

def token_mother_tongue():
    # Tokenize a sentence in **your mother tongue** — tokens per character vs. English?
    bengali = "কৃত্রিম বুদ্ধিমত্তা বিশ্বকে বদলে দিচ্ছে।"
    english = "Artificial intelligence is transforming the world."
    for label, s in [("Bengali", bengali), ("English", english)]:
        encoder = tiktoken.get_encoding("cl100k_base")
        tokens = encoder.encode(s)
        print(f"{label:>8} -> {len(tokens)} tokens for {len(s)} characters ({len(tokens)/len(s):.2f} tokens per character)")
    encoder = tiktoken.get_encoding("cl100k_base")
    tokens_bengali = encoder.encode(bengali)
    for token in tokens_bengali:
        print(f"Token ID: {token}, Token text: '{encoder.decode([token])}'")

def token_longest_word():
    # Find a single English word that splits into **4 or more tokens**.
    word = "pneumonoultramicroscopicsilicovolcanoconiosis"
    encoder = tiktoken.get_encoding("cl100k_base")
    n_tokens = len(encoder.encode(word))
    print(f"The longest word in English has {len(word)} characters and {n_tokens} tokens.")

def context_window():
    # A user pastes a 300-page book (~150k words). 
    # Roughly how many tokens (rule of thumb: ~1.3 tokens/word), 
    # and does it fit a 200k context window?
    docs = "This is a sample sentence." * 30_000 # ~150k words
    encoder = tiktoken.get_encoding("cl100k_base")
    n_tokens = len(encoder.encode(docs))
    print(f"Estimated tokens for the book: {n_tokens}")
    print(f"Does it fit in a 200k context window? {'Yes' if n_tokens <= 200_000 else 'No'}")

def chat(prompt, model=FREE_MODEL, max_tokens=None, temperature=0.1, **extra_kwargs):
    url = f"{BASE_URL}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        **extra_kwargs,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    response = requests.post(url, json=payload, headers=HEADERS, timeout=90)
    response.raise_for_status()
    return response.json()

def cross_check():
    # Cross-check your answers against the `usage` block of a real API call.
    prompt_english = "Artificial intelligence is transforming the world."
    prompt_bengali = "কৃত্রিম বুদ্ধিমত্তা বিশ্বকে বদলে দিচ্ছে।"
    response_english = chat(prompt_english)
    response_bengali = chat(prompt_bengali)
    token_mother_tongue()

    print("English prompt tokens:", response_english["usage"])
    print("Bengali prompt tokens:", response_bengali["usage"])

def chat_illusion():
    prompt = "Hi"
    response = chat(prompt)
    print(f"""You prompt: {prompt} takes only {len(tiktoken.get_encoding("cl100k_base").encode(prompt))} tokens,
          but the API counted {response["usage"]["prompt_tokens"]} prompt tokens,
          and the response takes {response["usage"]["completion_tokens"]} tokens,
          for a total of {response["usage"]["total_tokens"]} tokens.""")
    print("""The difference between prompt tokens and what is counted by API as prompt tokens
          is due to chat template and special tokens""")

def main():
    # token_test()
    # token_language_test()
    # token_price_estimate()
    # token_mother_tongue()
    # token_longest_word()
    # context_window()
    # cross_check()
    chat_illusion()
if __name__ == "__main__":
    main()
