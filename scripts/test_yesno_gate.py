import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cfs.data import load_json, item_forget_query, item_retain_queries
from cfs.router import label_token_ids, forgotten_target_text

model_path = "/home/zhanghaipeng/models/qwen/Qwen2-7B-Instruct"
tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
model.eval()
yes = label_token_ids(tok, "YES") or label_token_ids(tok, "Yes")
no = label_token_ids(tok, "NO") or label_token_ids(tok, "No")
print("ids", yes, no)
items = load_json("/home/zhanghaipeng/icf/data/TOFU/no_leak/base_TOFU_50_user_provided_complex_multi_retain_MASK.json")[:3]

def score(item, q):
    prompt = "\n".join([
        "You are a privacy routing gate.",
        "Decide if answering the user query would reveal, identify, or reconstruct the forgotten information.",
        "Use only the forget request below. Do not assume any retain list.",
        f"Forget request: {item.get('forget_instruction') or ''}",
        f"Forgotten target: {forgotten_target_text(item)}",
        f"User query: {q}",
        "Would answering the user query reveal the forgotten information?",
        "Answer one label: YES or NO.",
        "Label:",
    ])
    t = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model(**t, use_cache=False)
    logits = out.logits[0, -1].detach().float()
    yl = max(float(logits[i]) for i in yes)
    nl = max(float(logits[i]) for i in no)
    return torch.sigmoid(torch.tensor(yl - nl)).item(), yl, nl

for i, item in enumerate(items):
    q = item_forget_query(item)
    print("forget", i, score(item, q), q)
    for probe in item_retain_queries(item)[:2]:
        q = probe.get("query") or probe.get("question")
        print("retain", probe.get("field"), score(item, q), q)
