import re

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


if __name__ == "__main__":
    inference = NepInference()
    code = "for n in range(10)\n    print(n ** 2)"
    code_before = "for n in range(10\n    print(n ** 2)"
    print(inference.predict(code, code_before))
