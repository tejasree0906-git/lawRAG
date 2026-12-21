import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key is missing.")

client = Groq(api_key=api_key)

model_name = "openai/gpt-oss-20b"

question = "Explain artificial intelligence in one simple sentence."

start_time = time.perf_counter()

response = client.chat.completions.create(
    model=model_name,
    messages=[
        {
            "role": "user",
            "content": question
        }
    ],
    temperature=0,
    max_completion_tokens=512
)

end_time = time.perf_counter()

response_time = end_time - start_time


answer = response.choices[0].message.content

print("Question:", question)
print("Answer:", answer)
print("Model:", response.model)
print("Response time:", round(response_time, 2), "seconds")