import torch, math
from pathlib import Path

import torch.nn as nn
from config.paths import PRETRAINING_CHECKPOINT_DIR
import torch.nn.functional as F


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(data) <= block_size:
        raise ValueError
    start = torch.randint(0, len(data) - block_size, size=(batch_size, 1))
    offset = torch.arange(0, block_size)

    start_index = start + offset
    input_data = data[start_index]
    target_data = data[start_index + 1]
    input_data = input_data.to(device)
    target_data = target_data.to(device)
    return (input_data, target_data)


class Head(nn.Module):
    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        block_size = self.tril.shape[0]
        B, T, C = x.shape
        if T > block_size:
            raise ValueError("invalid sequence length")
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        head_size = k.shape[-1]
        k_transposed = k.transpose(-1, -2)
        attention_score = q @ k_transposed / head_size**0.5

        mask = self.tril[:T, :T]
        attention_score_masked = torch.masked_fill(
            attention_score,
            mask == 0,
            value=float("-inf"),
        )
        attention_weight = F.softmax(attention_score_masked, dim=-1)
        weight_dropout = self.dropout(attention_weight)
        output = weight_dropout @ v
        return output


class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, num_head, block_size, dropout=0):
        super().__init__()
        if n_embd % num_head != 0:
            raise ValueError("invalid n_embed and num_head")
        self.heads = nn.ModuleList(
            [
                Head(n_embd, n_embd // num_head, block_size, dropout)
                for _ in range(num_head)
            ]
        )
        self.projection = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output_seperated = [head(x) for head in self.heads]
        output = torch.concat(output_seperated, dim=-1)
        projection = self.projection(output)
        return self.dropout(projection)


class MultiHeadAttention_v2(nn.Module):
    def __init__(self, n_embd, num_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % num_head == 0
        self.num_head = num_head
        self.head_size = n_embd // num_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(n_embd, n_embd)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(1, 1, block_size, block_size)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        if T > self.tril.shape[-1]:
            raise ValueError(f"序列长度{T}超出上下文长度")
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        k_t = k.transpose(-1, -2)
        mask = self.tril[:, :, :T, :T]

        attention_score = torch.masked_fill(
            q @ k_t / self.head_size**0.5, mask == 0, float("-inf")
        )
        attention_weight = F.softmax(attention_score, dim=-1)
        heads_output = self.attention_dropout(attention_weight) @ v

        concat_output = heads_output.transpose(1, 2).contiguous().view(B, T, C)
        projection_output = self.projection(concat_output)
        return self.residual_dropout(projection_output)


class MultiHeadAttentionSDPA(nn.Module):

    def __init__(self, n_embd, num_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % num_head == 0
        self.num_head = num_head
        self.head_size = n_embd // num_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(n_embd, n_embd)
        self.block_size = block_size
        frequency = 10000.0 ** (
            torch.arange(0, self.head_size // 2) / -self.head_size * 2
        )
        frequency = torch.arange(0, block_size).view(block_size, 1) * frequency
        self.register_buffer("sin_cache", torch.sin(frequency), persistent=False)
        self.register_buffer("cos_cache", torch.cos(frequency), persistent=False)

    def forward(self, x, K: torch.Tensor | None = None, V: torch.Tensor | None = None):
        seq_len = K.shape[2] if K is not None else 0
        B, T, C = x.shape
        if T + seq_len > self.block_size:
            raise ValueError(f"序列长度{T+seq_len}超出上下文长度")
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_head, self.head_size).transpose(1, 2)
        sin_vector = self.sin_cache[seq_len : seq_len + T]
        cos_vector = self.cos_cache[seq_len : seq_len + T]
        q, k = rope(q, k, sin_vector, cos_vector)
        k = torch.concat((K, k), dim=2) if K is not None else k
        v = torch.concat((V, v), dim=2) if V is not None else v
        heads_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attention_dropout.p if self.training else 0.0,
            is_causal=True if K is None else False,
        )

        concat_output = heads_output.transpose(1, 2).contiguous().view(B, T, C)
        projection_output = self.projection(concat_output)
        return self.residual_dropout(projection_output), k, v


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gamma = nn.Parameter(data=torch.ones(size=(dim,)), requires_grad=True)
        # TODO：创建形状为 [dim]、初始值全为 1 的可学习参数 gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：x，形状 [B, T, dim]
        输出：y，形状 [B, T, dim]
        """
        # TODO：完成 RMSNorm 计算
        B, T, C = x.shape
        r = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) / C + self.eps)
        y = x / r * self.gamma
        return y


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout: float = 0.0):
        super().__init__()
        self.feedforward = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.feedforward(x)


class SwiGLU(nn.Module):

    def __init__(self, n_embd, dropout: float = 0.0):
        super().__init__()
        self.up = nn.Linear(n_embd, int(n_embd * 8 / 3))
        self.gate = nn.Linear(n_embd, int(n_embd * 8 / 3))
        self.down = nn.Linear(int(n_embd * 8 / 3), n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        u = self.up(x)
        g = F.silu(self.gate(x))
        return self.dropout(self.down(u * g))


class TransformerBlock(nn.Module):

    def __init__(self, n_embd, num_head, block_size, norm_cls, ffn_cls, dropout=0):
        super().__init__()
        self.heads = MultiHeadAttentionSDPA(n_embd, num_head, block_size, dropout)
        self.attention_norm = norm_cls(n_embd)
        self.feedforward_norm = norm_cls(n_embd)
        self.feedforward = ffn_cls(n_embd, dropout)

    def forward(self, x, K: torch.Tensor | None = None, V: torch.Tensor | None = None):
        x1, k, v = self.heads(self.attention_norm(x), K, V)
        x1 += x
        y = x1 + self.feedforward(self.feedforward_norm(x1))
        return y, k, v


class TinyLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        block_size: int,
        num_head: int,
        num_layer: int,
        norm_type: str,
        ffn_type: str,
        dropout: float = 0,
    ):
        super().__init__()

        if norm_type == "LayerNorm":
            norm_cls = nn.LayerNorm
        elif norm_type == "RMSNorm":
            norm_cls = RMSNorm
        else:
            raise ValueError(f"未知归一化类型：{norm_type}")
        if ffn_type == "GELU":
            ffn_cls = FeedForward
        elif ffn_type == "SwiGLU":
            ffn_cls = SwiGLU
        else:
            raise ValueError(f"未知前馈网络层类型：{ffn_type}")

        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size
        self.norm_type = norm_type
        self.ffn_type = ffn_type
        self.model_config = {
            "vocab_size": vocab_size,
            "n_embd": n_embd,
            "block_size": block_size,
            "num_layer": num_layer,
            "num_head": num_head,
            "dropout": dropout,
            "norm_type": norm_type,
            "ffn_type": ffn_type,
        }
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.model = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd, num_head, block_size, norm_cls, ffn_cls, dropout
                )
                for _ in range(num_layer)
            ]
            + [norm_cls(n_embd)]
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        generate=False,
        K: torch.Tensor | None = None,
        V: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if K is None:
            K, V = [None] * (len(self.model) - 1), [None] * (len(self.model) - 1)
        token_embedding = self.token_embedding_table(idx)
        for i in range(len(self.model) - 1):
            token_embedding, k, v = self.model[i](token_embedding, K[i], V[i])
            K[i] = k
            V[i] = v
        result = self.model[-1](token_embedding)
        logits = self.lm_head(result)

        if targets is None:
            loss = None
        else:
            result_reshaped = logits.reshape((-1, self.vocab_size))
            targets_reshaped = targets.reshape((-1))
            loss = F.cross_entropy(result_reshaped, targets_reshaped)
        self.K = K
        self.V = V
        return (logits, loss, K, V) if generate else (logits, loss)

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        eos_token,
        top_k: int = None,
        top_p: float = None,
        temperature: float = 0.8,
        use_cache=True,
        K=None,
        V=None,
        output_kv=False,
    ):

        result = idx
        logits = None
        stop = torch.zeros(size=(idx.shape[0], 1), dtype=torch.bool, device=idx.device)
        if temperature <= 0:
            raise ValueError("temperature必须大于0")

        for _ in range(max_new_tokens):
            context = result[:, max(0, result.shape[1] - self.block_size) :]
            if use_cache and K is not None and K[0].shape[2] + 1 > self.block_size:
                break
            logits, _, K, V = self(
                context if not use_cache or K is None else result[:, -1:],
                generate=True,
                K=K if use_cache else None,
                V=V if use_cache else None,
            )
            logits = logits[:, -1, :]

            new_token = sample(logits, temperature, stop, eos_token, top_p, top_k)
            result = torch.concat((result, new_token), dim=-1)
            stop |= new_token == eos_token
            if eos_token >= 0 and stop.all():
                break
        return (result, logits, K, V) if output_kv else (result, logits)


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int, alpha: float):
        super().__init__()
        if r <= 0:
            raise ValueError("r 必须为正整数")
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.base_layer = base_layer.requires_grad_(False)
        self.scaling = alpha / r
        self.A = nn.Linear(base_layer.in_features, r, bias=False).to(device, dtype)
        self.B = nn.Linear(r, base_layer.out_features, bias=False).to(device, dtype)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base_layer(x) + self.scaling * self.B(self.A(x))


def rope(q, k, sin_vector, cos_vector):
    B, H, T, d = q.shape
    even_q, odd_q = (
        q[:, :, :, ::2] * cos_vector - q[:, :, :, 1::2] * sin_vector,
        q[:, :, :, ::2] * sin_vector + q[:, :, :, 1::2] * cos_vector,
    )
    even_q = even_q.view(B, H, T, d // 2, 1)
    odd_q = odd_q.view(B, H, T, d // 2, 1)
    q = torch.concat(tensors=[even_q, odd_q], dim=-1).reshape(B, H, T, d)
    even_k, odd_k = (
        k[:, :, :, ::2] * cos_vector - k[:, :, :, 1::2] * sin_vector,
        k[:, :, :, ::2] * sin_vector + k[:, :, :, 1::2] * cos_vector,
    )
    even_k = even_k.view(B, H, T, d // 2, 1)
    odd_k = odd_k.view(B, H, T, d // 2, 1)
    k = torch.concat(tensors=[even_k, odd_k], dim=-1).reshape(B, H, T, d)
    return q, k


def sample(
    logits,
    temperature,
    stop,
    eos_token,
    top_p,
    top_k,
):
    if top_p is None:
        if top_k == 1:
            new_token = torch.argmax(logits, dim=-1, keepdim=True)
        elif top_k is not None and top_k <= 0:
            raise ValueError("top_k必须大于0")
        elif top_k is not None:
            k = min(top_k, logits.shape[-1])
            topk_logits, topk_indices = torch.topk(logits / temperature, k, dim=-1)
            topk_prob = torch.softmax(topk_logits, dim=-1)
            sample_position = torch.multinomial(topk_prob, 1)
            new_token = torch.gather(topk_indices, dim=-1, index=sample_position)
        else:
            prob = torch.softmax(logits / temperature, dim=-1)
            new_token = torch.multinomial(prob, 1)
    elif top_p <= 0 or top_p > 1:
        raise ValueError("invalid top_p")
    else:
        sorted_prob, sorted_indices = torch.sort(
            torch.softmax(logits / temperature, dim=-1), dim=-1, descending=True
        )
        cumsum_prob = torch.cumsum(sorted_prob, dim=-1)
        mask = cumsum_prob > top_p
        mask[:, 1:] = mask[:, :-1].clone()
        mask[:, 0] = False
        filter_prob = torch.masked_fill(sorted_prob, mask=mask, value=0)
        filter_prob = filter_prob / torch.sum(filter_prob, dim=-1, keepdim=True)
        sample_position = torch.multinomial(filter_prob, 1)
        new_token = torch.gather(sorted_indices, dim=-1, index=sample_position)
    new_token = new_token.masked_fill(stop, eos_token)
    return new_token


def rope_(q, k):
    B, H, T, d = q.shape
    frequency = 10000.0 ** (torch.arange(0, d // 2, device=q.device) / -d * 2)
    frequency = torch.arange(0, T, device=q.device).view(T, 1) * frequency
    sin_vector = torch.sin(frequency)
    cos_vector = torch.cos(frequency)
    q[:, :, :, ::2], q[:, :, :, 1::2] = (
        q[:, :, :, ::2] * cos_vector - q[:, :, :, 1::2] * sin_vector,
        q[:, :, :, ::2] * sin_vector + q[:, :, :, 1::2] * cos_vector,
    )
    k[:, :, :, ::2], k[:, :, :, 1::2] = (
        k[:, :, :, ::2] * cos_vector - k[:, :, :, 1::2] * sin_vector,
        k[:, :, :, ::2] * sin_vector + k[:, :, :, 1::2] * cos_vector,
    )
    return q, k


def train(
    model,
    optimizer,
    train_data,
    val_data,
    batch_size,
    block_size,
    steps,
    eval_iters,
    device,
    max_lr=1e-4,
    patience=3,
    min_delta=0.01,
    best_val_loss=float("inf"),
    start_step=0,
    non_improve=0,
    is_eval=True,
    path="",
    checkpoint_dir=None,
):

    model.train()

    for step in range(start_step + 1, 1 + steps):
        lr = get_lr(step, int(0.05 * steps), steps, max_lr, 0.1 * max_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        input_x, target = get_batch(
            data=train_data,
            batch_size=batch_size,
            block_size=block_size,
            device=device,
        )
        optimizer.zero_grad()
        _, loss = model(input_x, target)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        optimizer.step()
        if step % 100 == 0:
            print(
                f"{step}\ttrain loss:{loss.item():.4f}\tlr:{lr:.4e}\tgrad norm:{grad_norm:.4f}"
            )
        if (step % 1000 == 0 or step == steps) and is_eval:
            train_loss, eval_loss = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                eval_iters=eval_iters,
                device=device,
            )
            print(f"{step}\ttrain loss:{train_loss:.4f}\teval loss:{eval_loss:.4f}")
            best_val_loss, non_improve = save_model(
                best_val_loss=best_val_loss,
                current_train_loss=train_loss,
                current_eval_loss=eval_loss,
                min_delta=min_delta,
                model=model,
                non_improve=non_improve,
                optimizer=optimizer,
                step=step,
                path=path,
                checkpoint_dir=checkpoint_dir,
            )
            if non_improve >= patience:
                return


def save_model(
    best_val_loss,
    current_train_loss,
    current_eval_loss,
    non_improve,
    min_delta,
    model,
    optimizer,
    step,
    path,
    lora_config=None,
    checkpoint_dir=None,
):
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else PRETRAINING_CHECKPOINT_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if current_eval_loss < best_val_loss - min_delta:
        best_val_loss = current_eval_loss
        non_improve = 0
        torch.save(
            {
                "step": step,
                "model_config": model.model_config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": current_train_loss,
                "val_loss": best_val_loss,
                "best_val_loss": best_val_loss,
                "non_improve": non_improve,
                "lora_config": lora_config,
            },
            checkpoint_dir / ("best_checkpoint.pt" if path == "" else f"best_checkpoint_{path}.pt"),
        )
    else:
        non_improve += 1
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "model_config": model.model_config,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": current_train_loss,
            "val_loss": current_eval_loss,
            "best_val_loss": best_val_loss,
            "non_improve": non_improve,
            "lora_config": lora_config,
        },
        checkpoint_dir / ("last_checkpoint.pt" if path == "" else f"last_checkpoint_{path}.pt"),
    )
    return best_val_loss, non_improve


@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    batch_size,
    block_size,
    eval_iters,
    device,
):

    model.eval()
    train_loss = []
    eval_loss = []
    for i in range(eval_iters):
        input_x, target = get_batch(
            data=train_data,
            batch_size=batch_size,
            block_size=block_size,
            device=device,
        )
        _, loss = model(input_x, target)
        # if i % 10 == 0:
        #     print(i, "train eval:", loss.item())
        train_loss.append(loss.item())
    for i in range(eval_iters):
        input_x, target = get_batch(
            data=val_data,
            batch_size=batch_size,
            block_size=block_size,
            device=device,
        )
        _, loss = model(input_x, target)
        # if i % 100 == 0:
        #     print(i, "val eval:", loss.item())
        eval_loss.append(loss.item())
    model.train()
    return sum(train_loss) / len(train_loss), sum(eval_loss) / len(eval_loss)


def get_lr(step, warmup_step, total_step, max_lr, min_lr):
    if 0 <= step < warmup_step:
        return max_lr * step / warmup_step
    elif step <= total_step:
        return min_lr + (max_lr - min_lr) * 0.5 * (
            1 + math.cos(math.pi * (step - warmup_step) / (total_step - warmup_step))
        )
    else:
        return min_lr


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    #     batch_size = 4
    # #     vocab_size = 100
    # #     block_size = 16
    # #     n_embd = 128
    # #     num_head = 8
    # #     num_layer = 12
    # #     dropout = 0.1
    # #     steps = 100
    # #     data = torch.randint(
    # #         0,
    # #         100,
    # #         size=(1000,),
    # #         dtype=torch.long,
    # #         device=device,
    # #     )
    # #     train_data, val_data = data[:900], data[900:]
    # #     model = TinyLanguageModel(
    # #         vocab_size=vocab_size,
    # #         n_embd=n_embd,
    # #         block_size=block_size,
    # #         num_head=num_head,
    # #         num_layer=num_layer,
    # #         dropout=dropout,
    # #     ).to(device)
    # #     optimizer = torch.optim.AdamW(
    # #         params=model.parameters(),
    # #         lr=1e-3,
    # #     )
    # #     model, optimizer = train(
    # #         model=model,
    # #         optimizer=optimizer,
    # #         data=train_data,
    # #         batch_size=batch_size,
    # #         block_size=block_size,
    # #         steps=steps,
    # #         device=device,
    # #     )
    # #     train_loss, eval_loss = estimate_loss(
    # #         model=model,
    # #         train_data=train_data,
    # #         val_data=val_data,
    # #         batch_size=batch_size,
    # #         block_size=block_size,
    # #         eval_iters=20,
    # #         device=device,
    # #     )
    # #     print("average train loss:", train_loss)
    # #     print("average eval loss:", eval_loss)
    # # print("step:0,lr:", get_lr(0, 100, 1000, 1e-3, 1e-4))
    # # print("step:50,lr:", get_lr(50, 100, 1000, 1e-3, 1e-4))
    # # print("step:100,lr:", get_lr(100, 100, 1000, 1e-3, 1e-4))
    # # print("step:550,lr:", get_lr(550, 100, 1000, 1e-3, 1e-4))
    # # print("step:1000,lr:", get_lr(1000, 100, 1000, 1e-3, 1e-4))
    # # print("step:1100,lr:", get_lr(1100, 100, 1000, 1e-3, 1e-4))

    # norm = RMSNorm(dim=8)
    # norm2 = nn.RMSNorm(8, 1e-6)
    # weights = torch.randn_like(norm.gamma)

    # with torch.no_grad():
    #     norm.gamma.copy_(weights)
    #     norm2.weight.copy_(weights)

    # x = torch.randn(
    #     size=(2, 4, 8), dtype=torch.float32, requires_grad=True
    # )  # [1, 1, 2]
    # y = norm(x)
    # x2 = x.detach().clone().requires_grad_(True)
    # print("输入形状：", x.shape)  # torch.Size([2, 4, 8])
    # print("输出形状：", y.shape)  # torch.Size([2, 4, 8])

    # assert y.shape == x.shape
    # loss = torch.sum(y)
    # loss.backward()

    # # print(loss)
    # # print(f"handmadeRMSNorm\nx.grad:\t{x.grad}\nnorm.gamma.grad:\t{norm.gamma.grad}")
    # # gamma 初始为全 1 时，预期约为：
    # # tensor([[[0.8485, 1.1314]]])
    # y2 = norm2(x2)
    # loss = torch.sum(y2)
    # loss.backward()
    # # print(f"nn.RMSNorm\nx.grad:\t{x2.grad}\nnorm.gamma.grad:\t{norm2.weight.grad}")
    # print("y2-y:", (y2 - y).abs().max().item())
    # print("x2-x:", (x2.grad - x.grad).abs().max().item())
    # print("norm2-norm:", (norm2.weight.grad - norm.gamma.grad).abs().max().item())
    # x = torch.randn(2, 4, 128, requires_grad=True)
    # swiglu = SwiGLU(x.shape[-1])
    # y = swiglu(x)
    # assert x.shape == y.shape
    # loss = torch.sum(y)
    # loss.backward()
    # # 检查输入梯度
    # assert x.grad is not None, "输入梯度为 None"
    # assert torch.isfinite(x.grad).all().item(), "输入梯度含 NaN 或 Inf"

    # # 检查所有参数的梯度，包括 weight 和 bias
    # for name, param in swiglu.named_parameters():
    #     assert param.grad is not None, f"{name} 的梯度为 None"
    #     assert torch.isfinite(param.grad).all().item(), f"{name} 的梯度含 NaN 或 Inf"

    # print("梯度检查通过")
    base_layer = nn.Linear(128, 256, device=device, dtype=torch.float32)
    lora = LoRALinear(base_layer, 4, 8)
    optimizer = torch.optim.AdamW(lora.parameters())
    optimizer.zero_grad()
    x = torch.randn((2, 4, 128), device=device, dtype=torch.float32)
    output = lora(x)
    loss = torch.sum(output)
    loss.backward()
    optimizer.step()
    base_output = base_layer(x)
    optimizer.zero_grad()
    output2 = lora(x)
    output2.sum().backward()
    assert (base_output - output).abs().max().item() == 0
    assert output.shape == (2, 4, 256)
    print(f"base_layer.grad:{base_layer.weight.grad}")
    print(f"A.grad:\n{lora.A.weight.grad}")
    print(f"B.grad:\n{lora.B.weight.grad}")
