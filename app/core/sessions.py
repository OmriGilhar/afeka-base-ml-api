import uuid
from app.schemas.schemas import GPTConfig

"""
SESSION MANAGEMENT: The Configuration Store

WHY DO WE NEED THIS?
- We load ONE model, but want MANY different "personalities"
- Each user might want different settings (temperature, system prompt, etc.)
- Instead of "create 50 models", we store "50 configurations" and reuse 1 model

REAL-WORLD ANALOGY:
Think of a restaurant kitchen (the model) vs. different order tickets (sessions).
- Kitchen: One chef (GPU), handles all orders
- Order tickets: "Make it spicy", "No onions", "Extra cheese"
- Each ticket (session) customizes the output without needing a new kitchen

TEACHING NOTE: This is a KEY optimization pattern in ML APIs.
"""

class SessionStore:
    """
    In-memory store mapping UUID → GPTConfig.
    
    DESIGN CHOICE: Dictionary vs Database
    ✅ Dict: Fast, simple, perfect for teaching/prototyping
    ❌ Dict: Lost on server restart, not shared across multiple servers
    
    PRODUCTION UPGRADE:
    - Use Redis (in-memory database, distributed)
    - Use PostgreSQL (persistent, complex queries)
    - Use Memcached (simple key-value cache)
    """
    def __init__(self):
        # Simple Python dict: {uuid_string: GPTConfig_object}
        # Underscore = "private" (convention, not enforced)
        self._sessions = {}

    def create_session(self, config: GPTConfig) -> str:
        """
        Allocate a new session and return its UUID.
        
        UUID (Universally Unique IDentifier):
        - 128-bit number, virtually impossible to collide
        - Format: "550e8400-e29b-41d4-a716-446655440000"
        - Why not simple counters (1, 2, 3)? Security + distribution
        
        TEACHING NOTE: UUIDs enable distributed systems.
        Multiple servers can generate IDs without coordination.
        """
        session_id = str(uuid.uuid4())  # Generate random UUID v4
        self._sessions[session_id] = config  # Store config by ID
        return session_id  # Client saves this for future requests

    def get_session(self, session_id: str) -> GPTConfig:
        """
        Retrieve a session's configuration by UUID.
        
        TEACHING NOTE: We use .get() instead of [key] because:
        - .get() returns None if key doesn't exist (safe)
        - [key] raises KeyError if key doesn't exist (crashes)
        
        The caller (main.py) checks for None and returns 404.
        """
        return self._sessions.get(session_id)  # Returns None if not found

    def delete_session(self, session_id: str):
        """
        Clean up a session when the client is done.
        
        MEMORY MANAGEMENT:
        - Without this, sessions accumulate forever (memory leak!)
        - In production, add automatic expiration (TTL - Time To Live)
        - Example: Redis can auto-delete keys after 1 hour
        
        IDEMPOTENT: Safe to call multiple times (no error if already deleted)
        """
        if session_id in self._sessions:
            del self._sessions[session_id]  # Free the memory

# SINGLETON PATTERN: One shared store across the entire application
# All endpoints import THIS instance, ensuring everyone sees the same sessions
# Alternative: Dependency injection (more testable, more complex)
session_store = SessionStore()

"""
LAB EXTENSION CHALLENGES:

1. ADD EXPIRATION:
   - Store: {uuid: {"config": GPTConfig, "created_at": timestamp}}
   - Background task: Delete sessions older than 1 hour
   - Hint: Use asyncio.create_task() with a cleanup loop

2. ADD USAGE TRACKING:
   - Track: Number of generations per session
   - Display in a GET /sessions endpoint
   - Use case: Billing, rate limiting

3. ADD PERSISTENCE:
   - Save sessions to JSON file on shutdown
   - Load from file on startup
   - Hint: Implement in main.py lifespan

4. UPGRADE TO REDIS:
   - Install: pip install redis
   - Replace dict with: redis.Redis(host='localhost', port=6379)
   - Methods stay the same! (r.set(), r.get(), r.delete())
"""