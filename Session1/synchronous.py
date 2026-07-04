import time
from dotenv import load_dotenv
from openai import OpenAI
import os


BASE_URL = "https://openrouter.ai/api/v1"
load_dotenv()



DEFAULT_MODEL = "gpt-4o-mini"


def summarize_sync(client, document, model=DEFAULT_MODEL):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"Summarize in one short sentence: {document}"}],
    )
    return r.choices[0].message.content

def main():
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    t0 = time.perf_counter()
    docs = [
        "Python decorators wrap a function to add behavior without changing its body.",
        "Generators produce values lazily with yield, one at a time.",
        "Context managers (with-blocks) guarantee setup and cleanup.",
        "Python pydantic models help to structure the output of the LLM.",
        "Decorators are essential component of python programming in class and objects.",
        "Coroutines are python codes which are subjected inside async function.",
        "Strings are an important data type in python",
        "Lists and dictionaries are crucial data structures in python",
    ]
    tasks = [summarize_sync(client, d) for d in docs]  # one after another
    results = tasks
    t_seq = time.perf_counter() - t0
    for s in results:
        print("-", s)
    print(f"\nSequential: {t_seq:.2f}s for {len(docs)} calls")

if __name__ == "__main__":
    main()