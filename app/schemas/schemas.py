"""
SCHEMAS: API Data Models Using Pydantic

WHAT IS PYDANTIC?
- Data validation library that uses Python type hints
- Automatically validates incoming JSON against these schemas
- Generates OpenAPI documentation for FastAPI
- Converts between JSON ↔ Python objects

WHY USE IT?
✅ Type safety: Catches errors before they reach your code
✅ Auto-validation: "temperature must be between 0 and 1"
✅ Auto-documentation: FastAPI's /docs page uses these
✅ Developer experience: IDE autocomplete knows all fields

TEACHING NOTE: Without Pydantic, you'd need hundreds of lines
of if/else validation. Pydantic does it declaratively!
"""

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict

class GPTConfig(BaseModel):
    """
    Configuration for a single GPT session (persona + generation params).
    
    This is what clients send to /allocate to customize their LLM.
    Think: "Order customization" (spicy level, toppings, etc.)
    """
    # SYSTEM PROMPT: The "personality" instruction
    # Default makes it a general assistant, but clients can override:
    # - "You are a pirate named Dudu"
    # - "You are a Python tutor"
    # - "You are a Shakespearean poet"
    system_prompt: str = "You are a helpful assistant."
    
    # TEMPERATURE: Controls randomness/creativity (0.0 - 1.0)
    # - 0.0 = Deterministic, always picks most likely token
    # - 0.7 = Balanced (good default)
    # - 1.0 = Very creative, sometimes nonsensical
    # Field() adds validation: ge=greater-or-equal, le=less-or-equal
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    
    # TOP_P: Nucleus sampling (diversity control)
    # - Keeps top tokens whose cumulative probability = top_p
    # - 0.9 = "Use tokens that cover 90% of probability mass"
    # - Lower = less diverse, Higher = more diverse
    top_p: float = Field(default=0.9)
    
    # MAX_NEW_TOKENS: Maximum length of generated response
    # - 128 tokens ≈ 100 words
    # - Prevents infinite generation
    # - Trade-off: Higher = more complete answers, slower response
    max_new_tokens: int = Field(default=128)

    # PYDANTIC CONFIGURATION
    # This customizes how Pydantic behaves and generates docs
    model_config = ConfigDict(
        populate_by_name=True,  # Allow field aliases (not used here, but good practice)
        json_schema_extra={     # Shown in FastAPI's /docs as example
            "example": {
                "system_prompt": "You are a helpful assistant.",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 128,
            }
        },
    )

class AllocationResponse(BaseModel):
    """
    Response returned when a client allocates a new GPT session.
    
    TEACHING NOTE: Why a dedicated response model?
    - Clear API contract (clients know exactly what they'll get)
    - FastAPI uses this for automatic OpenAPI docs
    - Type safety: Can't accidentally return wrong structure
    - Versioning: Can add fields without breaking old clients
    """
    # The UUID that identifies this session
    # Client MUST save this to use in /generate requests
    gpt_uuid: str

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "gpt_uuid": "123e4567-e89b-12d3-a456-426614174000"
            }
        },
    )

class GenerateRequest(BaseModel):
    """
    Request body for the /generate endpoint.
    
    This contains everything needed to generate a response:
    1. Which session (gpt_uuid)
    2. What to say (prompt)
    3. Conversation context (history) - optional
    """
    # REQUIRED: The UUID from /allocate
    # FastAPI will return 422 if missing or wrong type
    gpt_uuid: str
    
    # REQUIRED: The user's current message/question
    prompt: str
    
    # OPTIONAL: Previous conversation turns for context
    # Format: [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    # Default = [] (empty list, stateless generation)
    # 
    # TEACHING NOTE: Optional vs Required
    # - Optional[X] = Can be None or X
    # - = [] sets default if field is missing in JSON
    # - Client can send multi-turn conversations for context-aware responses
    history: Optional[List[Dict[str, str]]] = []
    
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "gpt_uuid": "123e4567-e89b-12d3-a456-426614174000",
                "prompt": "What is the capital of France?",
                "history": [
                    {"role": "user", "content": "Hello, I have a geography question."},
                    {"role": "assistant", "content": "Of course! I'd be happy to help with geography."}
                ]
            }
        },
    )

class StreamChunk(BaseModel):
    """
    Response model for streaming chunks (Server-Sent Events).
    
    Used by /api/v1/generate/stream to send tokens in real-time.
    Each chunk contains either:
    - delta: A piece of the generated text (token or word)
    - finish_reason: Signal that generation is complete
    
    TEACHING NOTE: This follows the OpenAI/Anthropic SSE format.
    Clients parse these JSON objects from SSE "data:" lines.
    """
    # The generated text chunk (token)
    # Present during generation, None for the final message
    delta: Optional[str] = None
    
    # Why generation stopped: "stop" (natural) or "length" (hit limit)
    # Only present in the final chunk
    finish_reason: Optional[str] = None
    
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {"delta": "The"},
                {"delta": " capital"},
                {"delta": " of France is Paris."},
                {"finish_reason": "stop"}
            ]
        },
    )

# ============================================================================
# VALIDATION IN ACTION
# ============================================================================
# When a client sends JSON to /allocate:
#
# ✅ VALID:
# {"system_prompt": "You are Dudu", "temperature": 0.9}
# → Pydantic fills defaults for top_p and max_new_tokens
#
# ❌ INVALID:
# {"temperature": 1.5}
# → FastAPI returns 422: "temperature must be <= 1.0"
#
# ❌ INVALID:
# {"system_prompt": 12345}
# → FastAPI returns 422: "system_prompt must be a string"
#
# This all happens BEFORE your endpoint code runs!
# ============================================================================