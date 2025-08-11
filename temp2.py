import requests

from core.config import settings

url = "https://api.chatanywhere.tech/v1/models"

payload = {}
headers = {"Authorization": f"Bearer {settings.openai_api_key}"}

response = requests.request("GET", url, headers=headers, data=payload)

print(response.text)

k = {
    "object": "list",
    "data": [
        {"id": "gpt-5-ca", "object": "model", "created": 1715367049, "owned_by": "ca"},
        {
            "id": "gpt-4.1-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "text-embedding-3-large",
            "object": "model",
            "created": 1705953180,
            "owned_by": "openai",
        },
        {
            "id": "gpt-4.1-mini-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {"id": "gpt-4o-ca", "object": "model", "created": 1706048358, "owned_by": "ca"},
        {
            "id": "gpt-4o-mini-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "deepseek-r1",
            "object": "model",
            "created": 1706048358,
            "owned_by": "ca",
        },
        {
            "id": "text-embedding-3-small",
            "object": "model",
            "created": 1705948997,
            "owned_by": "openai",
        },
        {
            "id": "deepseek-chat",
            "object": "model",
            "created": 1706048358,
            "owned_by": "ca",
        },
        {
            "id": "gpt-5-mini-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "gpt-5-nano-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "gpt-3.5-turbo-ca",
            "object": "model",
            "created": 1706048358,
            "owned_by": "ca",
        },
        {
            "id": "deepseek-v3",
            "object": "model",
            "created": 1706048358,
            "owned_by": "ca",
        },
        {
            "id": "gpt-4o-mini-2024-07-18-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "deepseek-r1-250528",
            "object": "model",
            "created": 1706048358,
            "owned_by": "ca",
        },
        {
            "id": "gpt-4.1-nano-ca",
            "object": "model",
            "created": 1715367049,
            "owned_by": "ca",
        },
        {
            "id": "text-embedding-ada-002",
            "object": "model",
            "created": 1671217299,
            "owned_by": "openai",
        },
    ],
}
