import asyncio
import json
import unittest
from unittest.mock import AsyncMock

from recall import MAX_CONTEXT_CHARS, PREFIX, recall


class RecallTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, search, **overrides):
        options = {"user_id": "tenant-user", "consent": True, "query": "preferences"}
        return await recall(search, **(options | overrides))

    async def test_scoped_search(self):
        search = AsyncMock(return_value={"results": [{"user_id": "tenant-user", "memory": "tea"}]})
        self.assertEqual(await self.call(search), PREFIX + '["tea"]')
        search.assert_awaited_once_with("preferences", filters={"user_id": "tenant-user"}, top_k=5)

    async def test_no_consent(self):
        search = AsyncMock()
        self.assertIsNone(await self.call(search, consent=False))
        search.assert_not_awaited()

    async def test_invalid_scope_or_query(self):
        search = AsyncMock()
        for overrides in ({"user_id": "*"}, {"user_id": ""}, {"query": " "}, {"query": "x" * 2001}):
            self.assertIsNone(await self.call(search, **overrides))
        search.assert_not_awaited()

    async def test_foreign_and_malformed_records(self):
        search = AsyncMock(return_value={"results": [
            {"user_id": "other", "memory": "foreign"}, {"memory": "missing scope"},
            None, {"user_id": "tenant-user", "memory": 123},
            {"user_id": "tenant-user", "memory": "tea"},
        ]})
        self.assertEqual(await self.call(search), PREFIX + '["tea"]')

    async def test_invalid_envelope(self):
        for response in (None, [], {}, {"results": {}}, {"results": []}):
            self.assertIsNone(await self.call(AsyncMock(return_value=response)))

    async def test_context_budget(self):
        records = [{"user_id": "tenant-user", "memory": str(i) * 390} for i in range(6)]
        result = await self.call(AsyncMock(return_value={"results": records}))
        self.assertLessEqual(len(result), MAX_CONTEXT_CHARS)
        self.assertEqual(json.loads(result[len(PREFIX):]), ["0" * 390, "1" * 390])

    async def test_duplicate_and_overlong(self):
        records = [{"user_id": "tenant-user", "memory": v} for v in ("tea", "tea", "x" * 401)]
        self.assertEqual(await self.call(AsyncMock(return_value={"results": records})), PREFIX + '["tea"]')

    async def test_provider_error(self):
        self.assertIsNone(await self.call(AsyncMock(side_effect=RuntimeError("provider failed"))))

    async def test_timeout(self):
        cancelled = asyncio.Event()

        async def slow(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        self.assertIsNone(await self.call(slow, timeout=0.01))
        self.assertTrue(cancelled.is_set())

    async def test_caller_cancellation(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.call(AsyncMock(side_effect=asyncio.CancelledError))

    async def test_invalid_timeout(self):
        search = AsyncMock()
        for timeout in (0, float("nan"), 3):
            with self.assertRaises(ValueError):
                await self.call(search, timeout=timeout)
        search.assert_not_awaited()
