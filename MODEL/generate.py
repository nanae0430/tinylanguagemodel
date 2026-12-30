from MODEL.tinylanguagemodel import TinyLanguageModel, get_batch
import torch
from BPE.MinBPE import RegexTokenizer
from config.paths import PRETRAINING_CHECKPOINT_DIR, TOKENIZER_MODEL_PATH, VAL_TOKENS_PATH

torch.manual_seed(39)
device = "cuda" if torch.cuda.is_available() else "cpu"
best_checkpoint = torch.load(PRETRAINING_CHECKPOINT_DIR / "best_checkpoint_rope.pt", map_location=device, weights_only=True)
model = TinyLanguageModel(**best_checkpoint["model_config"])
model.load_state_dict(best_checkpoint["model_state_dict"])
model = model.to(device)
tokenizer = RegexTokenizer()
tokenizer.load(str(TOKENIZER_MODEL_PATH))
data = torch.load(VAL_TOKENS_PATH, map_location="cpu", weights_only=True)

model.eval()
prompt, _ = get_batch(data, 1, model.block_size, device)
print(f"prompt len:{prompt.shape[1]}")


result, logits_1, K, V = model.generate(
    prompt[:, :-1],
    10,
    eos_token=tokenizer.special_tokens["<|endoftext|>"],
    top_p=0.8,
)
print(f"result seq_len:{result.shape[1]}")
result, logits_2, K, V = model.generate(
    prompt,
    10,
    K=K,
    V=V,
    eos_token=tokenizer.special_tokens["<|endoftext|>"],
    top_p=0.8,
)
print(f"result seq_len:{result.shape[1]}")
