import re

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import (
    CODE_BEFORE_TEMPLATE,
    CODE_TEMPLATE,
    RESPONSE_TEMPLATE,
    SYSTEM_PROMPT,
)


class NepInference:
    def __init__(self, model_name="Qwen/Qwen2.5-Coder-7B", max_tokens_to_generate=32):
        self.device = torch.device("cuda")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        )
        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_tokens_to_generate = max_tokens_to_generate

    def predict(self, code: str, code_before: str | None):
        if code_before is not None:
            user_msg = CODE_BEFORE_TEMPLATE.format(code=code, code_before=code_before)
        else:
            user_msg = CODE_TEMPLATE.format(code=code)

        system_msg = SYSTEM_PROMPT.format(code=code)
        system_response = RESPONSE_TEMPLATE.format(code=code)
        input_text = system_msg + user_msg + system_response
        inp = self.tokenizer(
            input_text, return_tensors="pt", return_offsets_mapping=True
        )
        outs = self.model(**inp.to(self.device), use_cache=True)
        logits = outs.logits[0, :-1]
        token_ids = inp["input_ids"][0, 1:]
        loss_tens = torch.nn.functional.cross_entropy(
            logits, token_ids, reduction="none"
        )
        probs = torch.exp(-loss_tens)

        matches = list(re.finditer("```python\n", input_text))
        start_of_the_code = matches[-1].end()
        offset_mappings = inp["offset_mapping"][0]
        n = None
        for n, offset_mapping in enumerate(offset_mappings):
            if offset_mapping[0] >= start_of_the_code:
                break
        assert offset_mapping[0] == start_of_the_code
        # -1 because no predictions for the first token
        probs = probs[n - 1 : -2]
        probs[0] = 1.0
        offset_mappings = offset_mappings[n:]
        min_pos = torch.argmin(probs)

        generated_text, generated_completion = self.generate_completion(
            inp.input_ids[:, : min_pos + n],
            inp.input_ids[0, min_pos + n],
            outs.past_key_values,
        )
        num_lines = len(generated_text.split("\n"))
        line_num, offset = self.pos_to_line_offset(
            generated_text, offset_mappings[min_pos][0]
        )
        generated_lines = generated_text.split("\n")[line_num : line_num + num_lines]

        print(f"Generated text: '{generated_lines}'")

        min_prob = probs[min_pos].item()
        min_offset = offset_mappings[min_pos][0] - start_of_the_code
        return min_offset.item(), min_prob, generated_lines

    def pos_to_line_offset(self, s, pos):
        line_start = 0
        for i, c in enumerate(s):
            if i == pos:
                break
            if c == "\n":
                line_start = i + 1
        line_num = s[:pos].count("\n")
        offset = pos - line_start
        return line_num, offset

    @torch.no_grad()
    def generate_completion(
        self, input_ids: torch.Tensor, next_token_idx: torch.Tensor, past_key_values
    ) -> str:
        # Tokenize the input text
        past_key_values.crop(input_ids.size(1) - 1)
        outs = self.model(
            input_ids[:, -1:], past_key_values=past_key_values, use_cache=True
        )
        print("Old pkv seq len:", past_key_values.get_seq_length())
        past_key_values = outs.past_key_values
        print("New pkv seq len:", past_key_values.get_seq_length())
        topk = outs.logits[0, -1].topk(k=2).indices
        if topk[0] == next_token_idx:
            idx = topk[1]
        else:
            idx = topk[0]
        print(
            topk[0].item(),
            topk[1].item(),
            next_token_idx.item(),
            topk[0].item() == next_token_idx.item(),
        )
        # idx = topk[0]
        idxs = [idx]
        token_text = ""
        count = 0
        while "\n" not in token_text and count < self.max_tokens_to_generate:
            outs = self.model(idx.view(1, 1), past_key_values=past_key_values)
            past_key_values = outs.past_key_values
            idx = outs.logits[0, -1].argmax()
            idxs.append(idx)
            token_text = self.tokenizer.decode(idx)
            count += 1
        print("generated:", repr(self.tokenizer.decode(idxs)))
        prefix = self.tokenizer.decode(input_ids[0, :])
        generated = self.tokenizer.decode(idxs)
        return prefix + generated, generated


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    code: str
    code_before: str | None = None


class PredictionResponse(BaseModel):
    min_offset: int
    min_prob: float
    code_up_to_error: str
    generated_lines: list[str]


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
        min_offset, min_prob, generated_lines = inference.predict(
            request.code, request.code_before
        )
        code_up_to_error = request.code[:min_offset]

        return PredictionResponse(
            min_offset=min_offset,
            min_prob=min_prob,
            code_up_to_error=code_up_to_error,
            generated_lines=generated_lines,
        )
    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

# if __name__ == "__main__":
#     inference = NepInference()
#     code = "for n in range(10)\n    print(n ** 2)"
#     code_before = "for n in range(10\n    print(n ** 2)"
#     print(inference.predict(code, code_before))
