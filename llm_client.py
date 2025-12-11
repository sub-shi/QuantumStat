from google import genai
import os
from dotenv import load_dotenv
import asyncio

# Load .env file
load_dotenv()

class GeminiLLM:
    """
    Wrapper for google-genai SDK to match the same interface
    as OpenAI-style chat models.
    """

    def __init__(self, model="gemini-2.5-flash"):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("❌ GEMINI_API_KEY missing in .env file")

        # Create Gemini client
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def chat(self, messages):
        """
        Sync version for your alpha generator:
        - messages = [{role: "system", content: ...}, {role: "user", content: ...}]
        """

        system_prompt = ""
        user_prompt = ""

        for m in messages:
            if m["role"] == "system":
                system_prompt += m["content"] + "\n"
            elif m["role"] == "user":
                user_prompt += m["content"] + "\n"

        full_prompt = system_prompt + "\n" + user_prompt

        response = self.client.models.generate_content(
            model=self.model,
            contents=full_prompt
        )

        # Extract text output depending on SDK format
        if hasattr(response, "text"):
            return response.text.strip()

        elif hasattr(response, "candidates"):
            return response.candidates[0].content.parts[0].text.strip()

        return None

    async def achat(self, messages):
        """
        Optional async version if you want async alphas later.
        """

        system_prompt = ""
        user_prompt = ""

        for m in messages:
            if m["role"] == "system":
                system_prompt += m["content"] + "\n"
            elif m["role"] == "user":
                user_prompt += m["content"] + "\n"

        full_prompt = system_prompt + "\n" + user_prompt

        response = await asyncio.to_thread(
            self.client.models.generate_content,
            self.model,
            full_prompt,
        )

        if hasattr(response, "text"):
            return response.text.strip()

        elif hasattr(response, "candidates"):
            return response.candidates[0].content.parts[0].text.strip()

        return None
