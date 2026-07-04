import asyncio
import time
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
# Allow at most 3 concurrent API calls
sem = asyncio.Semaphore(3)

async def summarize_async(client, document, model="gpt-4o-mini"):
    async with sem:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user",
                   "content": f"Summarize in one short sesntence: {document}"}]
    )
    return response.choices[0].message.content

async def main():
    try:
        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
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
        t0 = time.perf_counter()
        tasks = [summarize_async(client, d) for d in docs]
        results = await asyncio.gather(*tasks)
        t_conc = time.perf_counter() - t0
        for s in results:
            print("-", s)
        print(f"\nConcurrent: {t_conc:.2f}s for {len(docs)} calls")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())