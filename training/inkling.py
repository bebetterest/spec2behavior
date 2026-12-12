"""Bind Inkling Mini to its native tokenizer and instruction channel."""

MINI_MODEL = "thinkingmachines/Inkling-2-Mini"
MINI_TOKENIZER = "h200k_base_chat"
# Published tokenizer at fcd43a4241eb71e9f56f5f4d4bb125438cc613d9.
MINI_PROBE_TEXT = "Prove the sequence converges."
MINI_PROBE_IDS = (34749, 149876, 152090, 190357, 13)
RENDERER = "tml_v0"
EFFORT = 0.0


def is_mini_model(model):
    return bool(model) and model.split(":", 1)[0] == MINI_MODEL


def mini_tokenizer(model):
    """Use Mini's published vocabulary even with Cookbook 0.7.0."""
    from tinker_cookbook.tokenizer_utils import TmlRenderersTokenizerAdapter
    from tml_renderers.tokenizers import H200kBaseChatTokenizer

    if not is_mini_model(model):
        raise ValueError(f"Expected Inkling-2-Mini, received {model!r}")
    tokenizer = TmlRenderersTokenizerAdapter(model, H200kBaseChatTokenizer())
    if tuple(tokenizer.encode(MINI_PROBE_TEXT)) != MINI_PROBE_IDS:
        raise ValueError("Inkling-2-Mini tokenizer does not match the published token IDs")
    return tokenizer


def checkpoint_run_id(path):
    prefix, _, parts = path.partition("://")
    run_id, _, asset = parts.partition("/")
    if prefix != "tinker" or not run_id or not asset:
        raise ValueError(f"Malformed Tinker checkpoint path: {path}")
    return run_id


def verify_mini_checkpoint(checkpoints, path, kind, **expected):
    """Check the recorded tokenizer before using saved weights or optimizer state."""
    checkpoint = next((cp for cp in checkpoints if cp.tinker_path == path), None)
    metadata = (checkpoint.user_metadata or {}) if checkpoint is not None else {}
    expected = {**expected, "tokenizer": MINI_TOKENIZER}
    if (checkpoint is None or checkpoint.checkpoint_type != kind
            or any(metadata.get(key) != value for key, value in expected.items())):
        raise ValueError(f"Inkling-2-Mini {kind} checkpoint {path} lacks matching {MINI_TOKENIZER} metadata")


def inkling_messages(messages):
    """Label developer instructions inside the native system channel."""
    return [
        {**message, "role": "system", "content": (
            "Developer instruction (subordinate to system instructions):\n" + message["content"]
        )} if message["role"] == "developer" else message
        for message in messages
    ]


def generation_kwargs(renderer_name, messages):
    if renderer_name == RENDERER:
        return inkling_messages(messages), {"effort": EFFORT}
    return messages, {}
