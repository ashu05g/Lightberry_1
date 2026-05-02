import asyncio
from collections.abc import Callable, Coroutine


async def take_first_done_and_discard[C](
    coroutines: list[Coroutine[None, None, C]],
) -> C:
    """Take the first completed coroutine and discard the rest.

    Args:
        coroutines: The coroutines to run in parallel.

    Returns:
        The result of the first completed coroutine.
    """
    done, not_done = await asyncio.wait(
        [asyncio.create_task(c) for c in coroutines], return_when=asyncio.FIRST_COMPLETED
    )
    first_result = done.pop().result()
    # Cancel the remaining tasks to try to avoid unnecessary work.
    for task in not_done:
        task.cancel()
    return first_result


async def call_and_race_coroutines[**P, R](
    count: int,
    function: Callable[P, Coroutine[None, None, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> R:
    """Call a function that produces a coroutine multiple times in parallel and return the first result.

    Args:
        count: The number of queries to issue in parallel.
        function: The function to call.
        *args: The arguments to pass to the function.
        **kwargs: The keyword arguments to pass to the function.
    """
    if count <= 0:
        raise ValueError("Count must be greater than 0.")
    return await take_first_done_and_discard([function(*args, **kwargs) for _ in range(count)])
