"""
MAIN.PY: The FastAPI Application Entry Point

This file is the "glue" that connects all components:
- FastAPI: Handles HTTP requests/responses
- SessionStore: Manages user configurations
- ModelServer: Runs the LLM (SHARED between standard & streaming)
- Queue: Serializes GPU access (SEPARATE queues for each pattern)

TEACHING NOTE: This is a typical API architecture pattern.
Each layer has a single responsibility (separation of concerns).

ARCHITECTURE UPDATE: We now support TWO generation patterns:
1. Standard (Non-Streaming): Traditional request-response
2. Streaming (SSE): Real-time token-by-token delivery

Both share the SAME model server (singleton) but use SEPARATE queues
and workers. This allows easy comparison of both approaches!
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import asyncio
import json
from app.schemas.schemas import GPTConfig, AllocationResponse, GenerateRequest
from app.core.sessions import session_store

# SHARED Model Server (Singleton)
# This is the SINGLE model instance used by both patterns
from app.core.model_base import model_server

# STANDARD (Non-Streaming) Implementation
# Uses traditional request-response pattern: wait for complete response
from app.core.standard.queue import request_queue, start_worker as start_standard_worker

# STREAMING (SSE) Implementation  
# Uses Server-Sent Events pattern: tokens delivered in real-time
from app.core.streaming.queue import stream_request_queue, start_worker as start_streaming_worker

# IMPORTANT: Both patterns use the SAME model server instance!
# We load only ONE model but use it in two different ways:
# - standard wrapper uses: model_server.generate() → blocks until complete
# - streaming wrapper uses: model_server.generate_stream() → returns iterator immediately

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    LIFESPAN MANAGER: Startup and shutdown hooks.
    
    WHY NEEDED?
    - Model loading takes 5-10 seconds (too slow per-request!)
    - We want to load ONCE at startup
    - Clean up resources (connections, files) at shutdown
    
    TEACHING NOTE: This replaces older @app.on_event("startup").
    Context managers ensure cleanup even if startup fails.
    
    DUAL-PATTERN ARCHITECTURE:
    We spawn TWO workers (standard + streaming) but load only ONE model.
    Both workers use the same model server, just different generation methods.
    """
    # === STARTUP PHASE ===
    print("🚀 Starting up API with DUAL patterns (standard + streaming)...")
    
    # Load model ONCE (both patterns share the same model!)
    # This loads the model into GPU memory - takes 5-10 seconds
    model_server.load()  # Load shared model (used by both patterns)
    
    # Start BOTH background workers
    start_standard_worker()   # Handles /api/v1/generate (traditional)
    start_streaming_worker()  # Handles /api/v1/generate/stream (SSE)
    
    print("✅ Both workers ready: Standard (request-response) + Streaming (SSE)")
    
    yield  # App runs here (handles requests between startup/shutdown)
    
    # === SHUTDOWN PHASE ===
    print("🛑 Shutting down...")
    # In production, you'd:
    # - Wait for both queues to empty: 
    #   await request_queue.join()
    #   await stream_request_queue.join()
    # - Close database connections
    # - Save metrics/logs

app = FastAPI(
    lifespan=lifespan,
    title="Afeka LLM API Lab",
    description="Teaching lab for building production-ready ML APIs"
)

@app.post("/api/v1/allocate", response_model=AllocationResponse)
async def allocate(config: GPTConfig):
    """
    ENDPOINT 1: Allocate a new GPT session.
    
    FLOW:
    1. Client sends configuration (system_prompt, temperature, etc.)
    2. We create a UUID and store the config
    3. Return UUID to client (they use it for generation)
    
    TEACHING NOTE: This is the "initialization" step.
    - Fast (no model loading, just dict insertion)
    - Enables multiple users with different personalities
    - FastAPI validates config via Pydantic automatically
    """
    uuid = session_store.create_session(config)
    return {"gpt_uuid": uuid}

@app.delete("/api/v1/deallocate")
async def deallocate(gpt_uuid: str):
    """
    ENDPOINT 2: Deallocate (clean up) a session.
    
    BEST PRACTICE: Always clean up when done!
    - Frees memory (important with thousands of sessions)
    - In production, sessions auto-expire (TTL)
    
    TEACHING NOTE: This is idempotent (safe to call multiple times).
    No error if UUID doesn't exist - we just return success.
    """
    session_store.delete_session(gpt_uuid)
    return {"status": "success"}

@app.post("/api/v1/generate")
async def generate(req: GenerateRequest):
    """
    ENDPOINT 3: Generate text using the LLM (STANDARD/NON-STREAMING VERSION).
    
    THIS IS THE TRADITIONAL REQUEST-RESPONSE ENDPOINT.
    Client waits for COMPLETE response before receiving ANY data.
    
    PATTERN: Request → Wait → Complete Response
    
    FLOW:
    1. Validate UUID exists (404 if not)
    2. Create a Future (async "promise" for the result)
    3. Put request in STANDARD queue (with Future attached)
    4. Await Future (blocks this client, but NOT the server)
    5. Worker processes request, sets Future result with COMPLETE text
    6. Client wakes up with full answer
    
    TEACHING NOTE: This is the "async bridge" pattern.
    - FastAPI endpoint: async (non-blocking I/O)
    - Queue worker: sync model.generate() call (GPU work)
    - Future: Connects them together
    
    COMPARISON WITH STREAMING:
    - This endpoint: Returns {"answer": "The capital of France is Paris."} all at once
    - Streaming endpoint: Sends tokens one-by-one via SSE
    
    USER EXPERIENCE:
    - Client sees loading spinner for 2-3 seconds
    - Then full response appears instantly
    - Good for: APIs, batch processing, short responses
    """
    # STEP 1: Validate session exists
    config = session_store.get_session(req.gpt_uuid)
    if not config:
        raise HTTPException(status_code=404, detail="GPT UUID not found")

    # STEP 2: Create Future (async result placeholder)
    # get_running_loop() = FastAPI's event loop
    future = asyncio.get_running_loop().create_future()
    
    # STEP 3: Enqueue request in STANDARD queue (non-blocking!)
    # The tuple contains everything the worker needs:
    # (prompt, config, history, future)
    # 
    # This goes to request_queue, which is processed by standard_worker
    await request_queue.put((req.prompt, config, req.history, future))
    
    # STEP 4: Wait for worker to complete (THIS CLIENT waits, server doesn't)
    # Other clients' requests are processed concurrently
    # 
    # The standard worker calls:
    # response = model_server.generate()  # Blocks until complete
    # future.set_result(response)         # Wakes us up with full text
    try:
        answer = await future  # Blocks until worker calls future.set_result()
        return {"answer": answer}
    except Exception as e:
        # Worker called future.set_exception(e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/generate/stream")
async def generate_stream(req: GenerateRequest):
    """
    ENDPOINT 4: Generate text with STREAMING (token-by-token) (STREAMING VERSION).
    
    THIS IS THE REAL-TIME ENDPOINT - like ChatGPT's typing effect!
    Client receives tokens as they are generated, not all at once.
    
    PATTERN: Request → Tokens → Tokens → ... → Done Signal
    
    FLOW:
    1. Validate UUID exists (404 if not)
    2. Create a Future for the streamer
    3. Put request in STREAMING queue (with Future attached)
    4. Await Future to get the TextIteratorStreamer
    5. Iterate over streamer, sending tokens via Server-Sent Events
    6. Send completion signal when done
    
    TEACHING NOTE: This uses Server-Sent Events (SSE), not WebSockets.
    - SSE: One-way server→client, simpler, works over HTTP
    - WebSocket: Two-way, more complex, requires upgrade handshake
    - For LLM streaming, SSE is the industry standard (OpenAI, Anthropic, etc.)
    
    SSE FORMAT:
    Each line starts with "data: " followed by JSON
    Example:
        data: {"delta": "The"}
        data: {"delta": " capital"}
        data: {"delta": " of"}
        data: {"delta": " France"}
        data: {"finish_reason": "stop"}
        data: [DONE]
    
    COMPARISON WITH STANDARD:
    - Standard endpoint: Returns complete JSON response after 2-3s wait
    - This endpoint: Sends SSE events as tokens arrive (first in ~100ms)
    
    USER EXPERIENCE:
    - Client sees first word in ~100ms
    - Text appears word-by-word like someone typing
    - Good for: Interactive UIs, chat interfaces, long responses
    
    BENEFITS:
    - Lower perceived latency (first token in ~100ms)
    - Better UX (users see progress, not a loading spinner)
    - Can handle very long responses (10,000+ tokens)
    - Client can cancel mid-stream
    """
    # STEP 1: Validate session exists
    config = session_store.get_session(req.gpt_uuid)
    if not config:
        raise HTTPException(status_code=404, detail="GPT UUID not found")

    # STEP 2: Define async generator for SSE events
    async def event_generator():
        """
        Async generator that yields SSE-formatted events.
        
        TEACHING NOTE: This function is a generator (uses yield).
        FastAPI's StreamingResponse consumes it to send data incrementally.
        Each yield sends one SSE message to the client.
        """
        # Create Future to receive the streamer from worker
        future = asyncio.get_running_loop().create_future()
        
        try:
            # STEP 3: Enqueue streaming request (non-blocking!)
            await stream_request_queue.put((req.prompt, config, req.history, future))
            
            # STEP 4: Wait for worker to return the streamer
            # The worker calls future.set_result(streamer)
            streamer = await future
            
            # STEP 5: Iterate over streamer, sending tokens as they arrive
            # The streamer blocks until a token is ready, then yields it
            # This is the "magic" - synchronous iteration in an async context
            for token in streamer:
                # Format as SSE event with JSON payload
                chunk = {"delta": token}
                yield f"data: {json.dumps(chunk)}\n\n"
            
            # STEP 6: Send completion signal
            # finish_reason tells client why generation stopped
            yield f"data: {json.dumps({'finish_reason': 'stop'})}\n\n"
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            # ERROR: Send error event to client
            error_chunk = {"error": str(e)}
            yield f"data: {json.dumps(error_chunk)}\n\n"
    
    # STEP 7: Return StreamingResponse
    # This tells FastAPI to send events incrementally (not buffer everything)
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",  # Don't cache streaming responses
            "Connection": "keep-alive",    # Keep connection open
            "X-Accel-Buffering": "no",    # Disable nginx buffering (if behind nginx)
        }
    )

# ============================================================================
# VISIT http://localhost:8000/docs for interactive API documentation!
# ============================================================================