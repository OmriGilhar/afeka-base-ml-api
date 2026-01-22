import uuid
from app.schemas.schemas import GPTConfig

class SessionStore:
    def __init__(self):
        # In production, this would be Redis. For the lab, a dict is fine.
        self._sessions = {}

    def create_session(self, config: GPTConfig) -> str:
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = config
        return session_id

    def get_session(self, session_id: str) -> GPTConfig:
        return self._sessions.get(session_id)

    def delete_session(self, session_id: str):
        if session_id in self._sessions:
            del self._sessions[session_id]

# Singleton instance
session_store = SessionStore()