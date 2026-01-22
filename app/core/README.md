# 🧠 Core Module: The Engine Room

Welcome to the `core/` folder - the heart of the LLM API! This is where the "business logic" lives, separate from HTTP handling (which lives in `main.py`).

## 📂 What's Inside

```
core/
├── model.py      # ModelServer: Loads & runs the LLM
├── queue.py      # Request queue & worker: Serializes GPU access
└── sessions.py   # SessionStore: Manages user configurations
```

## 🏗️ Architecture Pattern: Separation of Concerns

Each file has ONE responsibility:

| File | Responsibility | Why Separate? |
|------|---------------|---------------|
| `model.py` | LLM inference | Could swap Qwen for GPT-4, Llama, etc. |
| `queue.py` | Request serialization | Could add batching, priorities, etc. |
| `sessions.py` | Config storage | Could upgrade to Redis without touching model code |

When each component is independent, you can:
- Test them in isolation
- Replace implementations without breaking others
- Understand the system piece by piece

---

## 🔄 How They Work Together

### The Request Journey

```
     [Client Request]
           ↓
    ┌──────────────┐
    │   main.py    │ ← FastAPI endpoint receives request
    └──────┬───────┘
           ↓
    ┌──────────────┐
    │ sessions.py  │ ← "Does this UUID exist? Get config"
    └──────┬───────┘
           ↓
    ┌──────────────┐
    │  queue.py    │ ← "Add to queue, wait your turn"
    └──────┬───────┘
           ↓
    ┌──────────────┐
    │  model.py    │ ← "Generate response using GPU"
    └──────┬───────┘
           ↓
    [Response flows back up]
```

### Step-by-Step Interaction

1. **Allocation Phase** (`/allocate`)
   ```python
   sessions.py: create_session(config) → UUID
   ```
   - No model/queue involvement
   - Just stores configuration

2. **Generation Phase** (`/generate`)
   ```python
   sessions.py: get_session(uuid) → config
   queue.py: request_queue.put((prompt, config, history, future))
   queue.py: worker pulls request → calls model_server.generate()
   model.py: generate(prompt, config, history) → response
   queue.py: future.set_result(response)
   ```
   - All three components collaborate
   - Queue ensures only ONE generation at a time

3. **Cleanup Phase** (`/deallocate`)
   ```python
   sessions.py: delete_session(uuid)
   ```
   - No model/queue involvement
   - Just frees memory

---

## 🎓 Deep Dive: Each Component

### 1. `model.py` - The Brain

**What it does**: Loads the LLM and runs inference.

**Key Design Decisions**:
- ✅ **Singleton Pattern**: Load model ONCE, reuse for all requests
- ✅ **Device Detection**: Auto-select CUDA/MPS/CPU
- ✅ **Chat Templating**: Properly format conversations for the model
- ✅ **bfloat16 Precision**: 2x faster, 50% less memory

**Questions to Consider**:
- Q: Why load the model at startup, not per-request?
- A: Loading takes 5-10 seconds and uses 500MB RAM. Unacceptable per-request!

- Q: Why `torch.no_grad()`?
- A: We're not training (no backprop needed). Saves memory + 30% speedup.

- Q: Why slice `[:, input_length:]` when decoding?
- A: The model outputs INPUT+OUTPUT. We only want the NEW tokens.

---

### 2. `queue.py` - The Traffic Controller

**What it does**: Ensures GPU is accessed by ONE request at a time.

**Key Design Decisions**:
- ✅ **FIFO Queue**: Fair, simple, predictable
- ✅ **asyncio.Future**: Bridge between async FastAPI and sync GPU work
- ✅ **Background Worker**: Runs independently, processes queue forever

**Questions to Consider**:
- Q: Why not just call `model.generate()` directly in the endpoint?
- A: Multiple simultaneous calls would crash or fight for GPU memory!

- Q: What happens if 100 requests arrive at once?
- A: They queue up. First request takes 2s, 100th waits ~200s (2s × 100).

- Q: How does the client know when their response is ready?
- A: They `await future`. Python suspends that coroutine until worker sets result.

**Alternative Algorithms**:
- **Priority Queue**: VIPs skip the line (but low-priority can starve)
- **Round-Robin**: Fair per-user (prevents one user monopolizing)
- **Batching**: Process multiple requests together (complex, 3-5x throughput)

---

### 3. `sessions.py` - The Memory

**What it does**: Maps UUIDs to user configurations.

**Key Design Decisions**:
- ✅ **Dictionary Storage**: Fast, simple, perfect for teaching
- ✅ **UUID v4**: Universally unique IDs (no coordination needed)
- ✅ **Idempotent Deletion**: Safe to delete twice (no error)

**Questions to Consider**:
- Q: Why not just pass the full config with every `/generate` request?
- A: Wasteful! Config is ~200 bytes, sent 100 times = 20KB. Store once = 200 bytes.

- Q: What happens if the server restarts?
- A: All sessions are lost! (Dict is in-memory only)

- Q: How would you add persistence?
- A: Save to JSON on shutdown, load on startup. Or upgrade to Redis.

**Production Upgrades**:
- **Redis**: Distributed, persistent, shared across multiple servers
- **TTL (Time To Live)**: Auto-delete sessions after 1 hour
- **Usage Tracking**: Count generations per session (for billing/rate limits)

---

## 🧪 Testing Each Component

### Isolated Unit Tests (Example Ideas)

**model.py**:
```python
# Test device selection
assert model_server.device in ["cuda", "mps", "cpu"]

# Test generation with mock config
config = GPTConfig(system_prompt="You are helpful", temperature=0.7)
response = model_server.generate("Hello", config)
assert len(response) > 0
```

**queue.py**:
```python
# Test queue processes requests in order
results = []
for i in range(5):
    future = asyncio.Future()
    await request_queue.put((f"Request {i}", config, [], future))
    results.append(await future)
# Verify FIFO order
```

**sessions.py**:
```python
# Test create → get → delete
config = GPTConfig()
uuid = session_store.create_session(config)
assert session_store.get_session(uuid) == config
session_store.delete_session(uuid)
assert session_store.get_session(uuid) is None
```

---

## 🔬 Lab Experiments

### Experiment 1: Queue Visualization
Add logging to see queue depth:
```python
# In queue.py worker():
print(f"Queue size: {request_queue.qsize()}")
```
Run stress test and observe how queue grows/shrinks.

### Experiment 2: Remove the Queue
Try calling `model_server.generate()` directly in `/generate`:
```python
# What happens with 10 concurrent requests?
# Hint: Try it and observe GPU memory usage!
```

### Experiment 3: Session Expiration
Add timestamps to sessions:
```python
self._sessions[uuid] = {
    "config": config,
    "created_at": time.time()
}
```
Background task deletes old sessions every 60 seconds.

### Experiment 4: Multiple Workers
Change `start_worker()` to spawn 3 workers:
```python
for _ in range(3):
    asyncio.create_task(worker())
```
Q: Does throughput increase? Why/why not?
Hint: Think about GPU exclusivity!

---

## 🎯 Learning Objectives

After studying this folder, you should understand:

1. **Architectural Patterns**
   - Singleton pattern (model, sessions, queue)
   - Producer-consumer pattern (FastAPI → queue → worker)
   - Async/sync bridging (Future pattern)

2. **Concurrency Control**
   - Why GPUs need serialization
   - How queues prevent race conditions
   - Trade-offs between throughput and reliability

3. **Resource Management**
   - Model loading (once at startup)
   - Session lifecycle (create → use → delete)
   - Memory considerations (bfloat16, cleanup)

4. **Design Trade-offs**
   - Dict vs Redis (simplicity vs scalability)
   - FIFO vs Priority Queue (fairness vs QoS)
   - Single worker vs Batching (reliability vs throughput)

---

## 📚 Further Reading

- **asyncio Queues**: https://docs.python.org/3/library/asyncio-queue.html
- **Design Patterns**: "Gang of Four" - Singleton, Producer-Consumer
- **GPU Concurrency**: NVIDIA Multi-Process Service (MPS)
- **Load Balancing**: Round-robin, weighted, least-connections

---

## 💡 Questions for Discussion

1. If you had 1000 concurrent users, how would you modify this architecture?
2. What happens if the worker crashes mid-generation?
3. How could you add "cancel request" functionality?
4. Why use `asyncio.Future` instead of Python `threading.Event`?
5. Could you process batches of requests together? What changes needed?

---

**Remember**: This code prioritizes clarity over performance. Production systems are more complex, but they build on these same fundamental patterns!

Happy learning! 🚀
