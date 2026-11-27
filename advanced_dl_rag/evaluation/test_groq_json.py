import os
import asyncio
import instructor

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

class TestResponse(BaseModel):
    score: float
    reason: str

async def main():
    client = instructor.from_openai(
        AsyncOpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        ),
        mode=instructor.Mode.JSON,
    )

    result = await client.chat.completions.create(
        model="openai/gpt-oss-120b",
        response_model=TestResponse,
        messages=[
            {
                "role": "user",
                "content": "Return a score of 0.9 and reason 'The answer is correct'.",
            }
        ],
    )

    print(result)

if __name__ == "__main__":
    asyncio.run(main())