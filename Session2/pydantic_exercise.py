# 1. Add two fields to `Sentiment`: `topics: list[str]` and `is_actionable: bool`.
# 2. Run `classify_sentiment` on **5 reviews of your own**, printing the parsed objects.
# 3. Wrap the call in `try/except ValidationError` and print any failures instead of crashing.

from pydantic import BaseModel, Field, ValidationError
from openai import AsyncOpenAI
from typing import Literal
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()

class Sentiment(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reason: str = Field(description="Reason for the sentiment classification")
    topics: list[str] = Field(default_factory=list)
    is_actionable: bool = Field(description="Indicates if the sentiment is actionable")

async def classify_sentiment(review: str, model: str="gpt-4o-mini", client: AsyncOpenAI = None) -> Sentiment:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"Classify the sentiment of the review: {review}"}],
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "Sentiment",
                "schema": Sentiment.model_json_schema(),
            }
        }
    )
    raw = response.choices[0].message.content
    return Sentiment.model_validate_json(raw)

async def main():
    try:
        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        reviews = [
            "The product quality is outstanding and exceeded my expectations.",
            "I had a terrible experience with customer service; they were unhelpful.",
            "The app is okay, but it crashes frequently and needs improvement.",
            "Delivery was fast, but the packaging was damaged upon arrival.",
            "I love the new features in the latest update; very user-friendly!"
        ]
        tasks = [classify_sentiment(review, client=client) for review in reviews]
        results = await asyncio.gather(*tasks)
        for sentiment in results:
            print(f"Sentiment: {sentiment.label}, Confidence: {sentiment.confidence}, Reason: {sentiment.reason}, Topics: {sentiment.topics}, Actionable: {sentiment.is_actionable}")
    except ValidationError as ve:
        print(f"Validation error: {ve}")
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
        