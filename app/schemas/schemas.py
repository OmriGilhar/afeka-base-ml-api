from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict

# Configuration for a specific "GPT" persona/session
class GPTConfig(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    top_p: float = Field(default=0.9)
    max_new_tokens: int = Field(default=128)

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "system_prompt": "You are a helpful assistant.",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 128,
            }
        },
    )

        

# The response when a student allocates a new config
class AllocationResponse(BaseModel):
    gpt_uuid: str

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "gpt_uuid": "123e4567-e89b-12d3-a456-426614174000"
            }
        },
    )

# The request for generation
class GenerateRequest(BaseModel):
    gpt_uuid: str
    prompt: str
    history: Optional[List[Dict[str, str]]] = []
    
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "gpt_uuid": "123e4567-e89b-12d3-a456-426614174000",
                "prompt": "What is the capital of France?",
                "history": [
                    {"role": "user", "content": "What is the capital of France?"},
                    {"role": "assistant", "content": "The capital of France is Paris."}
                ]
            }
        },
    )