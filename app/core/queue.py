import asyncio
from app.core.model import model_server

"""
QUEUE-BASED ARCHITECTURE: The Heart of This API

THE PROBLEM:
- GPUs can only efficiently run ONE inference at a time
- If 10 requests hit the model simultaneously, they fight for GPU memory
- Result: Crashes, slowdowns, or incorrect outputs

THE SOLUTION:
- All requests go into a QUEUE (like a line at a coffee shop)
- ONE worker processes them sequentially
- Clients wait asynchronously (non-blocking) for their turn

QUEUE ALGORITHM CHOICE:
We use FIFO (First-In-First-Out) - the simplest "fair" approach.
Think: Coffee shop with ONE line, served in order of arrival.

ALTERNATIVES (for production systems):
1. FIFO (our choice):
   ✅ Simple, fair, predictable
   ❌ VIP users wait like everyone else
   
2. Priority Queue:
   ✅ Premium users get faster service
   ✅ Urgent requests jump ahead
   ❌ Low-priority requests can starve
   Example: Emergency room triage
   
3. Round-Robin:
   ✅ Fairness across multiple users
   ✅ Prevents one user from monopolizing
   ❌ More complex to implement
   Example: CPU scheduler giving time slices
   
4. Weighted Fair Queuing:
   ✅ Balance between priority and fairness
   ✅ Guarantees minimum service for all
   ❌ Complex algorithm
   Example: Network routers with QoS
   
5. Shortest Job First:
   ✅ Minimize average wait time
   ❌ Long requests starve
   ❌ Requires knowing request length upfront

TEACHING NOTE: This pattern sacrifices throughput for reliability.
In production, you'd use batching or multiple GPU workers.
"""

# asyncio.Queue: Thread-safe, async-compatible FIFO queue
# Requests wait here until the worker is ready
# EXTENSION IDEA: Use asyncio.PriorityQueue() for priority-based scheduling!
request_queue = asyncio.Queue()

async def worker():
    """
    Background task that processes generation requests ONE AT A TIME.
    
    TEACHING NOTE: This is the "single cashier" that serves customers in order.
    It runs forever in the background, started during app startup.
    """
    while True:  # Infinite loop - runs until app shuts down
        # BLOCKING CALL: Wait for next request (sleeps if queue is empty)
        # Returns 4 items: (prompt, config, history, future)
        prompt, config, history, future = await request_queue.get()
        
        try:
            # THE CRITICAL SECTION: Only ONE request enters here at a time
            # This is where the GPU is used - no race conditions possible!
            response = model_server.generate(prompt, config, history)
            
            # SUCCESS: Send result back to the waiting client
            # This "completes" the future, waking up the client's await
            future.set_result(response)
            
        except Exception as e:
            # ERROR: Send exception back to client (they'll get an HTTP 500)
            future.set_exception(e)
            
        finally:
            # ALWAYS mark task as done (even if it failed)
            # This is important for queue.join() if we ever use it
            request_queue.task_done()

def start_worker():
    """
    Spawns the background worker task.
    
    TEACHING NOTE: asyncio.create_task() runs the coroutine in the background.
    - This is called ONCE during app startup (in main.py lifespan)
    - The worker runs independently, waiting for queue items
    - Non-blocking: The app continues while the worker waits
    
    HOW IT CONNECTS TO CLIENTS:
    1. Client POST /generate → creates Future → adds to queue → awaits Future
    2. Worker pulls from queue → generates → sets Future result
    3. Client's await completes → returns response
    
    This is the "asyncio bridge" between FastAPI and the GPU!
    
    LAB EXTENSION CHALLENGE:
    Try implementing a Priority Queue:
    1. Change to: asyncio.PriorityQueue()
    2. Add priority to queue items: (priority, (prompt, config, history, future))
    3. Lower priority number = higher priority (e.g., 0 is urgent, 5 is low)
    4. Modify worker to unpack: priority, (prompt, config, history, future) = await...
    
    Question: What happens to low-priority requests under heavy load?
    """
    asyncio.create_task(worker())