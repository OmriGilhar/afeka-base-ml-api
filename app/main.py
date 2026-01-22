from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import asyncio
from app.schemas.schemas import GPTConfig, AllocationResponse, GenerateRequest
from app.core.sessions import session_store
from app.core.model import model_server
from app.core.queue import request_queue, start_worker

@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP
    model_server.load()
    start_worker() # Start the background GPU worker
    yield
    # SHUTDOWN (Cleanup)
    print("Shutting down...")

app = FastAPI(lifespan=lifespan)

@app.post("/api/v1/allocate", response_model=AllocationResponse)
async def allocate(config: GPTConfig):
    uuid = session_store.create_session(config)
    return {"gpt_uuid": uuid}

@app.delete("/api/v1/deallocate")
async def deallocate(gpt_uuid: str):
    session_store.delete_session(gpt_uuid)
    return {"status": "success"}

@app.post("/api/v1/generate")
async def generate(req: GenerateRequest):
    config = session_store.get_session(req.gpt_uuid)
    if not config:
        raise HTTPException(status_code=404, detail="GPT UUID not found")

    future = asyncio.get_running_loop().create_future()
    
    # Push all 4 pieces of data to the queue
    # 1. Prompt, 2. Config, 3. History, 4. Future
    await request_queue.put((req.prompt, config, req.history, future))
    
    try:
        answer = await future
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))