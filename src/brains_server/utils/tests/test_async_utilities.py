import asyncio

from brains_server.utils.async_utilities import take_first_done_and_discard


async def _slow_function() -> float:
    """A fake slow function."""
    await asyncio.sleep(0.1)
    return 0.1


async def _fast_function() -> float:
    """A fake fast function."""
    await asyncio.sleep(0.0)
    return 0.0


async def test_take_first_done_and_discard() -> None:
    """Test `take_first_done_and_discard` function."""
    assert await take_first_done_and_discard([_slow_function()]) == 0.1
    assert await take_first_done_and_discard([_fast_function()]) == 0.0
    assert await take_first_done_and_discard([_slow_function(), _fast_function()]) == 0.0
    assert await take_first_done_and_discard([_fast_function(), _slow_function()]) == 0.0
    assert await take_first_done_and_discard([_slow_function(), _fast_function(), _slow_function()]) == 0.0
    assert await take_first_done_and_discard([_slow_function(), _slow_function()]) == 0.1
