from openai import AsyncOpenAI
import metering
from services.providers.base import LLMProvider

_PROMPT_SUFFIX = (
    "\n\nProvide a comprehensive answer with the top options ranked. "
    "Use numbered rankings (1., 2., 3. …) where appropriate."
)


class OpenAIProvider(LLMProvider):
    name = "chatgpt"
    label = "ChatGPT (OpenAI)"
    color = "#16a34a"

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._client = AsyncOpenAI(api_key=api_key) if api_key else None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def query(self, question: str) -> str:
        response = await self._client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=800,
            messages=[{"role": "user", "content": question + _PROMPT_SUFFIX}],
        )
        u = response.usage
        metering.record("gpt-4o-mini", u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
        return response.choices[0].message.content
