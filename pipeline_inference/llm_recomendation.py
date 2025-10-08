import os
import ast
import time
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()


def llm_setup():
    try:
        api_key = os.getenv("openai_key")
        openai = OpenAI(api_key=api_key)
        return openai
    except Exception as e:
        print("Error configuring LLM:", e)
        llm = None
        return llm



def openai_inference(prompt):
    api_key = os.getenv("openai_key")
    openai = OpenAI(api_key=api_key)
    messages=[{"role": "system", "content": prompt}]
    completion = openai.chat.completions.create(
    model="gpt-5-nano",
    messages=messages,
    )
    completion = completion.choices[0].message.content.strip()
    return completion