"""
MAIN.PY: The FastAPI Application Entry Point

This file is the "glue" that connects all components:
- FastAPI: Handles HTTP requests/responses
- SessionStore: Manages user configurations
- ModelServer: Runs the LLM
- Queue: Serializes GPU access

TEACHING NOTE: This is a typical API architecture pattern.
Each layer has a single responsibility (separation of concerns).
"""

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import asyncio
from app.schemas.schemas import GPTConfig, AllocationResponse, GenerateRequest
from app.core.sessions import session_store
from app.core.model import model_server
from app.core.queue import request_queue, start_worker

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
    """
    # === STARTUP PHASE ===
    print("🚀 Starting up...")
    model_server.load()  # Load model into GPU memory (SLOW!)
    start_worker()       # Spawn background queue worker
    
    yield  # App runs here (handles requests between startup/shutdown)
    
    # === SHUTDOWN PHASE ===
    print("🛑 Shutting down...")
    # In production, you'd:
    # - Wait for queue to empty: await request_queue.join()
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
    ENDPOINT 3: Generate text using the LLM.
    
    THIS IS THE CORE ENDPOINT - where the magic happens!
    
    FLOW:
    1. Validate UUID exists (404 if not)
    2. Create a Future (async "promise" for the result)
    3. Put request in queue (with Future attached)
    4. Await Future (blocks this client, but NOT the server)
    5. Worker processes request, sets Future result
    6. Client wakes up with answer
    
    TEACHING NOTE: This is the "async bridge" pattern.
    - FastAPI endpoint: async (non-blocking I/O)
    - Queue worker: sync model.generate() call (GPU work)
    - Future: Connects them together
    """
    # STEP 1: Validate session exists
    config = session_store.get_session(req.gpt_uuid)
    if not config:
        raise HTTPException(status_code=404, detail="GPT UUID not found")

    # STEP 2: Create Future (async result placeholder)
    # get_running_loop() = FastAPI's event loop
    future = asyncio.get_running_loop().create_future()
    
    # STEP 3: Enqueue request (non-blocking!)
    # The tuple contains everything the worker needs:
    # (prompt, config, history, future)
    await request_queue.put((req.prompt, config, req.history, future))
    
    # STEP 4: Wait for worker to complete (THIS CLIENT waits, server doesn't)
    # Other clients' requests are processed concurrently
    try:
        answer = await future  # Blocks until worker calls future.set_result()
        return {"answer": answer}
    except Exception as e:
        # Worker called future.set_exception(e)
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# VISIT http://localhost:8000/docs for interactive API documentation!
# ============================================================================