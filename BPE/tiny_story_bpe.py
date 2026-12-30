"""Split TinyStories and train the project's byte-level BPE tokenizer."""
import time

from BPE.MinBPE import RegexTokenizer
from config.paths import (
    TINY_STORIES_TEXT_PATH, TOKENIZERS_DIR, TRAIN_TEXT_PATH, VAL_TEXT_PATH, ensure_dir,
)


def main() -> None:
    if not TINY_STORIES_TEXT_PATH.is_file():
        raise FileNotFoundError(f"TinyStories source not found: {TINY_STORIES_TEXT_PATH}")
    text = TINY_STORIES_TEXT_PATH.read_text(encoding="utf-8")
    eos_token = "<|endoftext|>"
    raw_split_index = int(0.9 * len(text))
    eos_index = text.rfind(eos_token, 0, raw_split_index)
    if eos_index < 0:
        raise ValueError(f"Could not find {eos_token!r} before the 90% split point")

    split_index = eos_index + len(eos_token)
    train_text, val_text = text[:split_index], text[split_index:]
    ensure_dir(TOKENIZERS_DIR)
    ensure_dir(TRAIN_TEXT_PATH.parent)

    tokenizer = RegexTokenizer()
    tokenizer.register_special_tokens({"<|endoftext|>": 2000, "<|PADDING|>": 2001})
    start_time = time.perf_counter()
    tokenizer.train(corpus=train_text, vocab_size=2000)
    tokenizer.save(str(TOKENIZERS_DIR / "tiny_story"))
    elapsed = time.perf_counter() - start_time

    TRAIN_TEXT_PATH.write_text(train_text, encoding="utf-8")
    VAL_TEXT_PATH.write_text(val_text, encoding="utf-8")
    print(f"Tokenizer training completed in {elapsed:.3f}s")
    print(f"Tokenizer: {TOKENIZERS_DIR / 'tiny_story'}")
    print(f"Train text: {TRAIN_TEXT_PATH}")
    print(f"Validation text: {VAL_TEXT_PATH}")


if __name__ == "__main__":
    main()
