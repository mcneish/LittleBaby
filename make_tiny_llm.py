"""
Build the tiniest practical Llama-architecture LLM and save it as a GGUF file
that Jan (llama.cpp) can load. No training: the weights are random, except for
one hand-wired "bias" channel that keeps the output to readable characters.

Usage:  .venv/bin/python make_tiny_llm.py   ->  tiny-llm.gguf
"""
import numpy as np
import gguf

# ---------------------------------------------------------------- model size
N_EMBD = 64          # hidden size
N_HEAD = 1           # one attention head of size 64 (a head size llama.cpp kernels like)
N_LAYER = 1          # a single transformer block
N_FF = 128           # feed-forward hidden size
N_CTX = 2048         # context window advertised to Jan
SEED = 42

# ---------------------------------------------------------------- tokenizer
# SentencePiece-style ("llama") vocab: control tokens, one token per printable
# ASCII character (space is written as U+2581 '▁'), plus the 256 byte-fallback
# tokens llama.cpp needs to encode any other character (emoji, accents...).
T = gguf.TokenType
tokens, types = [], []

def add(tok, typ):
    tokens.append(tok); types.append(typ)
    return len(tokens) - 1

UNK = add("<unk>", T.UNKNOWN)
BOS = add("<s>", T.CONTROL)
EOS = add("</s>", T.CONTROL)
IM_START = add("<|im_start|>", T.CONTROL)
IM_END = add("<|im_end|>", T.CONTROL)

readable = [IM_END]                            # tokens the model is allowed to emit
readable.append(add("▁", T.NORMAL))       # space
for c in range(0x21, 0x7F):                    # ! .. ~
    readable.append(add(chr(c), T.NORMAL))
for b in range(256):
    i = add(f"<0x{b:02X}>", T.BYTE)
    if b == 0x0A:                              # newline is only reachable as a byte token
        readable.append(i)

VOCAB = len(tokens)

# ---------------------------------------------------------------- weights
rng = np.random.default_rng(SEED)

def rand(*shape, scale=0.02):
    return (rng.standard_normal(shape) * scale).astype(np.float16)

# Dimension 0 of the hidden state is a constant "bias" channel: every token
# embedding puts a big value there, so after the final RMSNorm it is ~constant.
# The output matrix then reads that channel to boost readable tokens and bury
# the rest (byte junk, <unk>, <s>, ...). That's a bias term built from a weight.
BIAS_CH, BIAS_IN, BIAS_OUT = 0, 1.0, 0.6

tok_embd = rand(VOCAB, N_EMBD)
tok_embd[:, BIAS_CH] = BIAS_IN

output = rand(VOCAB, N_EMBD, scale=0.5)        # big random logits = varied gibberish
output[:, BIAS_CH] = -BIAS_OUT
output[readable, BIAS_CH] = BIAS_OUT

tensors = {
    "token_embd.weight": tok_embd,
    "output_norm.weight": np.ones(N_EMBD, dtype=np.float32),
    "output.weight": output,
}
for i in range(N_LAYER):
    p = f"blk.{i}."
    tensors.update({
        p + "attn_norm.weight": np.ones(N_EMBD, dtype=np.float32),
        p + "attn_q.weight": rand(N_EMBD, N_EMBD),
        p + "attn_k.weight": rand(N_EMBD, N_EMBD),
        p + "attn_v.weight": rand(N_EMBD, N_EMBD),
        p + "attn_output.weight": rand(N_EMBD, N_EMBD),
        p + "ffn_norm.weight": np.ones(N_EMBD, dtype=np.float32),
        p + "ffn_gate.weight": rand(N_FF, N_EMBD),
        p + "ffn_up.weight": rand(N_FF, N_EMBD),
        p + "ffn_down.weight": rand(N_EMBD, N_FF),
    })

# ---------------------------------------------------------------- write GGUF
CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

w = gguf.GGUFWriter("tiny-llm.gguf", arch="llama")
w.add_name("Tiny LLM (untrained)")
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
w.add_vocab_size(VOCAB)
w.add_context_length(N_CTX)
w.add_embedding_length(N_EMBD)
w.add_block_count(N_LAYER)
w.add_feed_forward_length(N_FF)
w.add_head_count(N_HEAD)
w.add_head_count_kv(N_HEAD)
w.add_rope_dimension_count(N_EMBD // N_HEAD)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-5)

w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_types(types)
w.add_token_scores([0.0] * VOCAB)
w.add_unk_token_id(UNK)
w.add_bos_token_id(BOS)
w.add_eos_token_id(IM_END)      # stop generating at end of the assistant turn
w.add_add_bos_token(False)
w.add_add_space_prefix(False)
w.add_chat_template(CHATML)

for name, data in tensors.items():
    w.add_tensor(name, data)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

n_params = sum(t.size for t in tensors.values())
print(f"wrote tiny-llm.gguf: {n_params:,} parameters, vocab {VOCAB}")
