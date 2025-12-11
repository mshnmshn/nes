import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import (
    CODE_BEFORE_TEMPLATE,
    SYSTEM_PROMPT,
    CODE_TEMPLATE,
    RESPONSE_TEMPLATE
)


class NepInference:
    def __init__(self, model_name="Qwen/Qwen2.5-Coder-7B"):
        self.device = torch.device('cuda')
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        )
        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def predict(self, code: str, code_before: str | None):
        if code_before is not None:
            user_msg = CODE_BEFORE_TEMPLATE.format(
                code=code,
                code_before=code_before
            )
        else:
            user_msg = CODE_TEMPLATE.format(code=code)

        system_msg = SYSTEM_PROMPT.format(code=code)
        system_response = RESPONSE_TEMPLATE.format(code=code)
        input_text = system_msg + user_msg + system_response
        inp = self.tokenizer(
            input_text,
            return_tensors="pt",
            return_offsets_mapping=True
        )
        outs = self.model(**inp.to(self.device))
        logits = outs.logits[0, :-1]
        token_ids = inp['input_ids'][0, 1:]
        loss_tens = torch.nn.functional.cross_entropy(logits, token_ids, reduction='none')
        probs = torch.exp(-loss_tens)

        matches = list(re.finditer('```python\n', input_text))
        start_of_the_code = matches[-1].end()
        offset_mappings = inp['offset_mapping'][0]
        for n, offset_mapping in enumerate(offset_mappings):
            if offset_mapping[0] >= start_of_the_code:
                break
        assert offset_mapping[0] == start_of_the_code
        probs = probs[n - 1:]
        offset_mappings = offset_mappings[n:]
        min_pos = torch.argmin(probs)
        min_prob = probs[min_pos].item()
        min_offset = offset_mappings[min_pos][0] - start_of_the_code
        print(code[:min_offset])
        return min_offset.item(), min_prob


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    code: str
    code_before: str | None = None


class PredictionResponse(BaseModel):
    min_offset: int
    min_prob: float
    code_up_to_error: str


# Initialize FastAPI app
app = FastAPI(title="NepInference API", description="API for code error prediction")

# Global inference object (loaded on startup)
inference = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global inference
    print("Loading NepInference model...")
    inference = NepInference()
    print("Model loaded successfully!")


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "ok", "message": "NepInference API is running"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict error location in code

    Args:
        code: The code to analyze
        code_before: Optional previous version of the code

    Returns:
        min_offset: Character offset where error is most likely
        min_prob: Probability at that position
        code_up_to_error: Code up to the error position
    """
    if inference is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        min_offset, min_prob = inference.predict(request.code, request.code_before)
        code_up_to_error = request.code[:min_offset]

        return PredictionResponse(
            min_offset=min_offset,
            min_prob=min_prob,
            code_up_to_error=code_up_to_error
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# if __name__ == "__main__":
#     inference = NepInference()
#     code = "for n in range(10)\n    print(n ** 2)"
#     code_before = "for n in range(10\n    print(n ** 2)"
#     print(inference.predict(code, code_before))
