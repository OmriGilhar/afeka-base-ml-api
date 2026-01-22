import asyncio
from app.core.model import model_server

# The queue that holds pending generation tasks
request_queue = asyncio.Queue()

async def worker():
    while True:
        # We must now unpack FOUR items from the queue
        prompt, config, history, future = await request_queue.get()
        
        try:
            # Pass the history into the generate function
            response = model_server.generate(prompt, config, history)
            future.set_result(response)
        except Exception as e:
            future.set_exception(e)
        finally:
            request_queue.task_done()

# Start the worker task (usually done in lifespan)
def start_worker():
    asyncio.create_task(worker())