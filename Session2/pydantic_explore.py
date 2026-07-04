from pydantic import BaseModel, Field, ValidationError
from typing import Literal

class Sentiment(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reason: str = Field(description="Reason for the sentiment classification")

def main():
    try: 
        data = {"label": "positive", "confidence": 2.0, "reason": "The text expresses happiness and satisfaction."}
        sentiment = Sentiment(**data)
        print(getattr(sentiment, "label"))
        print(getattr(sentiment, "confidence"))
        print(getattr(sentiment, "reason"))
    except ValidationError as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()

