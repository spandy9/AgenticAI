from pydantic import BaseModel, Field
from openai import OpenAI
from typing import Literal
from dotenv import load_dotenv
import os

load_dotenv()

class Sentiment(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reason: str = Field(description="Reason for the sentiment classification")

def main():
    try:
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        review = "The delivery was on time and the food was absolutely delicious."
        model = 'gpt-4o-mini'
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user",
                       "content": f"Analyze the sentiment of the following review: {review}"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "Sentiment",
                    "schema": Sentiment.model_json_schema(),
                }
            }
        )
        raw = response.choices[0].message.content
        sentiment = Sentiment.model_validate_json(raw)
        print(f"Sentiment: {sentiment.label}, Confidence: {sentiment.confidence}, Reason: {sentiment.reason}")
    except Exception as e:
        print(f"An error occurred: {e}")
    return

if __name__ == "__main__":
    main()
    
