import os, math
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("OPENAI_API_KEY")
assert API_KEY, "Set OPENAI_API_KEY in your .env or shell before running."  

BASE_URL = "https://api.openai.com/v1"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

LOGPROB_MODEL = "gpt-4o-mini"


def token_distribution(prompt, model=LOGPROB_MODEL, n=15, temperature=0.1):
    system_prompt = {
        "role": "system",
        "content": "You are a raw text continuation engine. Output ONLY the very next logical token to continue the user's text. Do not start a new sentence unless grammatically appropriate. Do not add quotes or chat formatting."
    }
    url = f"{BASE_URL}/chat/completions"
    payload = {
        "model": model,
        "messages": [system_prompt, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": n,
        "max_tokens": 1, 
    }
    response = requests.post(url, headers=HEADERS, json=payload, timeout=90)
    response.raise_for_status()
    try:
        logprobs = response.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, TypeError, IndexError):
        raise RuntimeError("Model did not return logprobs.")
    return [(t['token'], math.exp(t['logprob'])) for t in logprobs]

def show(dist, title=""):
    if title:
        print(title)
    for tok_str, p in dist:
        print(f"  {p:6.1%}  {'#' * int(p * 50):<50} {tok_str!r}")

def main():
    prompt1 = "My favourite hobby is"
    dist = token_distribution(prompt1)
    show(dist, title=f"The next token after: {prompt1}")
    print("Note how the token distribution shifted")
    prompt2 = "I am terrified of water. My favourite hobby is"
    dist = token_distribution(prompt2)
    show(dist, title=f"The next token after: {prompt2}")
    print("The token distribution shifted")
    print("Let's see a flatter token distribution")
    prompt3 = "There was a time when "
    dist = token_distribution(prompt3)
    show(dist, title=f"The next token after: {prompt3}")

if __name__ == "__main__":
    main()
    