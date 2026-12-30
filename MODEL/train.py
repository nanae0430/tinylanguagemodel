from BPE.MinBPE import RegexTokenizer
from MODEL.tinylanguagemodel import TinyLanguageModel, train
import torch

from config.paths import PRETRAINING_CHECKPOINT_DIR, TOKENIZER_MODEL_PATH, TRAIN_TOKENS_PATH, VAL_TOKENS_PATH, ensure_dir

torch.manual_seed(39)

# with open("./train_text.txt", "r", encoding="utf-8") as f:
#     train_text = f.read()
# with open("./val_text.txt", "r", encoding="utf-8") as f:
#     val_text = f.read()
load_checkpoint = False

batch_size = 32
block_size = 128
n_embd = 128
num_head = 8
num_layer = 8
steps = 20000
eval_iters = 100
lr = 0.001
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = RegexTokenizer()
tokenizer.load(str(TOKENIZER_MODEL_PATH))
vocab_size = len(tokenizer.vocab)
norm_types = ["LayerNorm", "RMSNorm"]
ffn_types = ["GELU", "SwiGLU"]

# train_data = tokenizer.encode(train_text, {"<|endoftext|>"})
# val_data = tokenizer.encode(val_text, {"<|endoftext|>"})
# train_data = torch.tensor(train_data, dtype=torch.long)
# val_data = torch.tensor(val_data, dtype=torch.long)
# torch.save(train_data, "./train_tensor.pt")
# torch.save(val_data, "./val_tensor.pt")

ensure_dir(PRETRAINING_CHECKPOINT_DIR)
train_data = torch.load(TRAIN_TOKENS_PATH, map_location="cpu", weights_only=True)
val_data = torch.load(VAL_TOKENS_PATH, map_location="cpu", weights_only=True)
if load_checkpoint:
    path = "RMSNorm_SwiGLU"
    check_point = torch.load(PRETRAINING_CHECKPOINT_DIR / f"last_checkpoint_{path}.pt", map_location=device, weights_only=True)
    model = TinyLanguageModel(**check_point["model_config"]).to(device)
    model.load_state_dict(check_point["model_state_dict"])
    optimizer = torch.optim.AdamW(params=model.parameters())
    optimizer.load_state_dict(check_point["optimizer_state_dict"])
    start_step = check_point["step"]
    non_improve = check_point["non_improve"]
    best_val_loss = check_point["best_val_loss"]
    train(
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        batch_size=batch_size,
        block_size=model.block_size,
        steps=steps + 1000,
        eval_iters=100,
        device=device,
        best_val_loss=best_val_loss,
        start_step=start_step,
        non_improve=non_improve,
        path=path,
    )
else:
    # for norm_type in norm_types:
    #     for ffn_type in ffn_types:
    #         path = norm_type + "_" + ffn_type
    #         model = TinyLanguageModel(
    #             vocab_size,
    #             n_embd,
    #             block_size,
    #             num_head,
    #             num_layer,
    #             norm_type=norm_type,
    #             ffn_type=ffn_type,
    #             dropout=0.1,
    #         )
    #         model = model.to(device)
    #         optimizer = torch.optim.AdamW(params=model.parameters(), lr=0.001)
    #         print("-" * 5 + path + "-" * 5)
    #         train(
    #             model=model,
    #             optimizer=optimizer,
    #             train_data=train_data,
    #             val_data=val_data,
    #             batch_size=batch_size,
    #             block_size=block_size,
    #             steps=steps,
    #             eval_iters=eval_iters,
    #             device=device,
    #             max_lr=lr,
    #             path=path,
    #         )
    ffn_type = "SwiGLU"
    norm_type = "RMSNorm"
    path = norm_type + "_" + ffn_type
    model = TinyLanguageModel(
        vocab_size,
        n_embd,
        block_size,
        num_head,
        num_layer,
        norm_type=norm_type,
        ffn_type=ffn_type,
        dropout=0.1,
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=0.001)
    print("-" * 5 + path + "-" * 5)
    train(
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        batch_size=batch_size,
        block_size=block_size,
        steps=steps,
        eval_iters=eval_iters,
        device=device,
        max_lr=lr,
        path=path,
    )
