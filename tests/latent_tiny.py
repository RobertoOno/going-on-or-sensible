"""For the tests of conatus/latent: models of the candidates' architectures with a few
layers of random weights, and a tokenizer of words. No language model is loaded."""

WIDTH, VOCAB = 32, 50
KINDS = ("qwen3", "llama", "qwen3_5")  # the architectures of the candidates of config/latent.yaml


def tiny(kind: str):
    """A model of the architecture ``kind``, small and with random weights."""
    import mlx.core as mx

    mx.random.seed(0)
    shared = {"hidden_size": WIDTH, "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": VOCAB, "head_dim": 8}
    if kind == "qwen3":
        from mlx_lm.models import qwen3

        return qwen3.Model(
            qwen3.ModelArgs(model_type="qwen3", num_hidden_layers=3, rms_norm_eps=1e-6, max_position_embeddings=128, tie_word_embeddings=True, rope_theta=10000.0, **shared)
        )
    if kind == "llama":
        from mlx_lm.models import llama

        return llama.Model(llama.ModelArgs(model_type="llama", num_hidden_layers=3, rms_norm_eps=1e-5, **shared))
    from mlx_lm.models import qwen3_5

    text = {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "full_attention_interval": 2,  # layers of both kinds: linear and full attention
        "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 8, **shared,
    }  # fmt: skip
    return qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))


class Words:
    """A tokenizer of words: a word is a token, numbered as it is first met. With ``bos``,
    a text begins with that token, as some models' texts do."""

    def __init__(self, bos: int | None = None):
        self.bos_token_id = bos
        self._ids: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self._ids.setdefault(word, 2 + len(self._ids) % (VOCAB - 2)) for word in text.split()]
        return ([self.bos_token_id] if add_special_tokens and self.bos_token_id is not None else []) + ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)  # the numbers themselves: words are not kept by number

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **template) -> str:
        return f"user says {messages[0]['content']} assistant says"
