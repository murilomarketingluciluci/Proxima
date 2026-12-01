"""Asynchronous interface to the Proxima gateway."""
import asyncio
from functools import partial
from .client import Proxima


class AsyncProxima:
    def __init__(self, base_url=None, api_key=None, default_model="auto"):
        self._client = Proxima(base_url=base_url, api_key=api_key, default_model=default_model)
        self.base_url = self._client.base_url
        self._lock = asyncio.Lock()
        self._closed = False

    async def _invoke(self, method, *args, **kwargs):
        async with self._lock:
            if self._closed:
                raise RuntimeError("Client is closed")
            loop = asyncio.get_running_loop()
            future = loop.run_in_executor(None, partial(getattr(self._client, method), *args, **kwargs))
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(future)
                except Exception:
                    pass
                raise

    async def chat(self, message="", **kwargs):
        return await self._invoke("chat", message, **kwargs)

    async def models(self):
        return await self._invoke("models")

    async def get_models(self):
        return await self.models()

    async def get_functions(self):
        return await self._invoke("get_functions")

    async def get_stats(self):
        return await self._invoke("get_stats")

    async def status(self):
        return await self._invoke("status")

    async def new_conversation(self, provider):
        return await self._invoke("new_conversation", provider)

    async def close(self):
        async with self._lock:
            if not self._closed:
                self._client.close()
                self._closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()

    async def search(self, *args, **kwargs):
        return await self._invoke("search", *args, **kwargs)

    async def ddg_search(self, *args, **kwargs):
        return await self._invoke("ddg_search", *args, **kwargs)

    async def scrape(self, *args, **kwargs):
        return await self._invoke("scrape", *args, **kwargs)

    async def code(self, *args, **kwargs):
        return await self._invoke("code", *args, **kwargs)

    async def translate(self, *args, **kwargs):
        return await self._invoke("translate", *args, **kwargs)

    async def brainstorm(self, *args, **kwargs):
        return await self._invoke("brainstorm", *args, **kwargs)

    async def analyze(self, *args, **kwargs):
        return await self._invoke("analyze", *args, **kwargs)

    async def security_audit(self, *args, **kwargs):
        return await self._invoke("security_audit", *args, **kwargs)

    async def crew(self, *args, **kwargs):
        return await self._invoke("crew", *args, **kwargs)

    async def battle(self, *args, **kwargs):
        return await self._invoke("battle", *args, **kwargs)
