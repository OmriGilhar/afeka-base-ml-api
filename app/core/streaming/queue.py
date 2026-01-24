import asyncio
from app.core.streaming.model import streaming_model_wrapper

"""
STREAMING QUEUE ARCHITECTURE: Real-Time Token Delivery (STREAMING VERSION)

THE PROBLEM (Same as standard):
- GPUs can only efficiently run ONE inference at a time
- If 10 requests hit the model simultaneously, they fight for GPU memory
- Result: Crashes, slowdowns, or incorrect outputs

THE SOLUTION (Enhanced for streaming):
- All requests go into a QUEUE (like a line at a coffee shop)
- ONE worker processes them sequentially
- But now: Clients get an ITERATOR instead of waiting for complete response

TEACHING NOTE: This is the STREAMING version.
The worker returns an ITERATOR immediately, not the complete response.
The client iterates over it to receive tokens in real-time.

COMPARISON WITH STANDARD:
- Standard: generate() → wait 3s → return "Complete text"
- Streaming: generate_stream() → return iterator → yields tokens as ready

KEY INSIGHT:
Both queue patterns (standard & streaming) serialize GPU access.
The DIFFERENCE is HOW the result is returned to the client:
- Standard: future.set_result(response_text)
- Streaming: future.set_result(streamer_iterator)

ALGORITHM CHOICE:
We use FIFO (First-In-First-Out) - same as standard version.
Fair and predictable. Streaming doesn't change the queue algorithm!

ALTERNATIVES (same as standard):
1. FIFO (our choice): Simple, fair
2. Priority Queue: VIPs first
3. Round-Robin: Fair per-user
4. Weighted Fair Queuing: Balanced
5. Shortest Job First: Minimize average wait

TEACHING NOTE: Streaming improves USER EXPERIENCE (perceived latency),
but doesn't improve THROUGHPUT. Queue depth is the same.
"""

# asyncio.Queue: Thread-safe, async-compatible FIFO queue
# Streaming requests wait here until the worker is ready
stream_request_queue = asyncio.Queue()

async def stream_worker():
    """
    Background task that processes STREAMING generation requests (STREAMING VERSION).
    
    TEACHING NOTE: This is the "single cashier" for streaming requests.
    It runs forever in the background, started during app startup.
    
    KEY DIFFERENCE from standard worker:
    Instead of returning the final text, we return the streamer iterator
    itself. The endpoint then iterates over it to send tokens via SSE.
    
    FLOW:
    1. Wait for next request (blocks if queue empty)
    2. Extract: prompt, config, history, future
    3. Call model.generate_stream() → Returns IMMEDIATELY with iterator
    4. Set future result with iterator → Client wakes up
    5. Client iterates over iterator → Gets tokens in real-time
    6. Repeat forever
    
    COMPARISON WITH STANDARD WORKER:
    
    Standard Worker:
    ```python
    response = model_server.generate(prompt, config, history)  # Blocks 3s
    future.set_result(response)  # Client gets: "The capital of France is Paris."
    ```
    
    Streaming Worker:
    ```python
    streamer = model_server.generate_stream(prompt, config, history)  # Returns immediately
    future.set_result(streamer)  # Client gets: <iterator>
    # Client then does:
    # for token in streamer:
    #     send_to_client(token)  # "The", " capital", " of", ...
    ```
    
    THREADING MODEL:
    The streamer is thread-safe - it can be passed between threads/coroutines safely.
    The generation happens in a background thread (inside model_server.generate_stream),
    and tokens flow to this worker through the streamer.
    
    WHY THIS WORKS:
    1. Worker calls generate_stream() → returns streamer immediately
    2. Worker sets future.set_result(streamer) → endpoint wakes up
    3. Endpoint iterates streamer → gets tokens as they're generated
    4. Background thread (in model.py) generates tokens → streamer yields them
    """
    while True:  # Infinite loop - runs until app shuts down
        # BLOCKING CALL: Wait for next streaming request (sleeps if queue is empty)
        # Returns 4 items: (prompt, config, history, future)
        prompt, config, history, future = await stream_request_queue.get()
        
        try:
            # THE CRITICAL SECTION: Only ONE request enters here at a time
            # This is where the GPU is used - no race conditions possible!
            # 
            # ⚠️ KEY DIFFERENCE FROM STANDARD:
            # This call returns IMMEDIATELY with an iterator (not the final text).
            # The iterator yields tokens as they're generated in the background.
            # The endpoint can start sending tokens to the client right away!
            # 
            # TIMELINE:
            # t=0ms:   Call generate_stream()
            # t=10ms:  Function returns with streamer iterator
            # t=100ms: First token available in streamer
            # t=150ms: Second token available
            # ... continues until generation complete
            streamer = streaming_model_wrapper.generate_stream(prompt, config, history)
            
            # SUCCESS: Send the streamer back to the waiting endpoint
            # The endpoint will iterate over it to send tokens via SSE
            # 
            # The endpoint does:
            # ```python
            # streamer = await future  # Gets the iterator
            # for token in streamer:   # Iterates to get tokens
            #     yield f"data: {json.dumps({'delta': token})}\n\n"
            # ```
            # 
            # COMPARISON:
            # - Standard: future.set_result("The capital of France is Paris.")
            # - Streaming: future.set_result(<iterator>)
            future.set_result(streamer)
            
        except Exception as e:
            # ERROR: Send exception back to client (they'll get an HTTP 500)
            future.set_exception(e)
            
        finally:
            # ALWAYS mark task as done (even if it failed)
            # This is important for queue.join() if we ever use it
            stream_request_queue.task_done()

def start_worker():
    """
    Spawns the background streaming worker task.
    
    TEACHING NOTE: asyncio.create_task() runs the coroutine in the background.
    - This is called ONCE during app startup (in main.py lifespan)
    - The worker runs independently, waiting for queue items
    - Non-blocking: The app continues while the worker waits
    
    HOW IT CONNECTS TO CLIENTS (STREAMING MODE):
    1. Client POST /generate/stream → creates Future → adds to queue → awaits Future
    2. Worker pulls from queue → calls generate_stream() → gets iterator → sets Future
    3. Client's await completes → gets iterator → iterates for tokens
    4. Tokens flow via Server-Sent Events (SSE) to client in real-time
    
    This is the "asyncio bridge" between FastAPI and the GPU!
    
    COMPARISON WITH STANDARD:
    - Standard worker: Returns complete text → client gets response all at once
    - Streaming worker: Returns iterator → client gets tokens incrementally
    
    WHY TWO WORKERS?
    In main.py, we spawn BOTH workers:
    - start_standard_worker() for /api/v1/generate
    - start_streaming_worker() for /api/v1/generate/stream
    
    Both serialize GPU access (only one generates at a time).
    The difference is the response pattern, not the queue mechanism.
    
    LAB EXTENSION CHALLENGE:
    Try adding request type logging:
    ```python
    # In stream_worker():
    print(f"Streaming request - Queue size: {stream_request_queue.qsize()}")
    ```
    Run the comparison test and observe how both queues behave!
    
    Question: If you send 5 standard + 5 streaming requests simultaneously,
    how do they interleave? Why?
    """
    asyncio.create_task(stream_worker())
