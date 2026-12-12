"""
Turn littlebaby_english.txt (hand-written word types, grammar, topics and word pairs)
into the weights of a Llama-architecture model and save it in models/.

No training: every weight is calculated directly from the text file.

How the network computes the next word
  * Each word's embedding is five 1s: a constant, its word type, its own
    "pair" slot (or a shared blank slot), its topic, and (for verbs) the topic
    of words that fit after it ("eat" wants food).
  * The output matrix row for word w holds log P(w | previous word type) for
    every word type, plus pair bonuses and topic bonuses. So the dot product of
    (previous word's embedding) . (row for w) is the log-probability of w.
  * Attention head 1 is hand-wired to average the topics of all meaningful
    words so far, so replies lean toward the conversation's subject.
  * Attention head 2 finds the most recent verb or sentence start and reports
    "this sentence has a verb" (+1) or "no verb yet" (-1). With a verb, endings
    like "." get more likely and new verbs less likely; without one, the reverse.
    Head 2 also carries the found verb's "wants" topic, so "I eat the big..."
    prefers food words even with words in between.
  * Attention head 3 finds the most recent subject-like word and reports
    singular (+1) or plural (-1), so verbs agree: "the cat likes", "the cats like".
  * The feed-forward layer is all zeros (the format requires one; it does nothing).

Usage:  .venv/bin/python build_word_llm.py
"""
import math
import os
import re
from collections import defaultdict

import numpy as np
import gguf

SRC = "littlebaby_english.txt"
BASENAME, VERSION = "LittleBaby", "4.0"   # bump MAJOR for new network design, MINOR for lexicon/tuning
BOUNDARY = {"START", "PERIOD", "EXCL", "QMARK"}   # a capital letter comes next
NEG = -30.0          # "never": a logit this low is effectively probability 0
PAIR_FLOOR = -4.0    # a listed pair is allowed even if the grammar forbids it
TOPIC_BONUS = 6.0    # output weight on the topic channel
TOPIC_GAIN = 0.5     # how strongly attention writes the topic mix
ATTN_FOCUS = 11.0    # attention query/key size: focus on meaningful words

# Head 2: "does the current sentence have a verb yet?"
VERB_SIGNAL = ("VT_", "VI_", "VL_", "BE_", "MODAL", "DO_Q", "INTERJ")   # +1: has its verb
RESET_SIGNAL = {"PERIOD", "EXCL", "QMARK", "START", "SUB"}                 # -1: new clause
FINITE_VERBS = ("_3S", "_PAST", "BE_", "MODAL")      # damped once the sentence has a verb
ENDINGS = {"PERIOD", "EXCL", "QMARK"}                # boosted once the sentence has a verb
VERB_STATE_GAIN = 0.5    # how strongly head 2 writes its +1/-1 answer
VERB_STATE_NATS = 1.5    # how much that answer shifts word choice (log units)
RECENCY_PAIR = 25        # RoPE pair: rotates 0.00075 rad/word, so ~2000 words fit in 90 degrees
RECENCY_SLOPE = 6.0      # attention score lost per word of distance
CANDIDATE_SCORE = 500.0  # heads 2 and 3 ignore words they are not looking for

MEANING_GAIN = 0.5       # how strongly head 2 writes the verb's "wants" topic
MEANING_BONUS = 2.5      # log-units boost for words the most recent verb wants

# Head 3: "is the most recent subject one thing (+1) or several (-1)?"
SINGULAR = {"PRON_3S", "NOUN_SG", "NOUN_MASS", "NAME", "DET_A", "DET_AN", "DET_SG"}
PLURAL = {"PRON_PL", "PRON_I", "NOUN_PL", "DET_PL"}     # "I" takes plural verb forms: I like
NUMBER_STATE_GAIN = 0.5
NUMBER_STATE_NATS = 3.0  # how hard verbs are pushed to agree (log units)


# ------------------------------------------------------------------ parse
def parse(path):
    topics, entries, aliases, grammar, pairs, wants, verb_base = [], [], {}, {}, {}, {}, {}
    section, cls, topic, verb_kind = None, None, None, None

    def weighted(spec):
        out = []
        for part in spec.split(","):
            name, w = part.split()
            out.append((name, float(w)))
        return out

    for raw in open(path, encoding="utf-8"):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("@topics"):
            topics = line.split()[1:]
        elif line.startswith("@class"):
            section, cls, topic = "class", line.split()[1], None
        elif line.startswith("@verbs"):
            section, verb_kind, topic = "verbs", line.split()[1], None
        elif line.startswith("@topic"):
            topic = line.split()[1]
            topic = None if topic == "none" else topic
        elif line.startswith("@alias"):
            name, spec = line[len("@alias"):].split(":", 1)
            aliases[name.strip()] = weighted(spec)
        elif line.startswith("@grammar"):
            section = "grammar"
        elif line.startswith("@pairs"):
            section = "pairs"
        elif line.startswith("@wants"):
            section = "wants"
        elif section == "class":
            for tok in line.split():
                m = re.fullmatch(r"(.+?)(\^)?(?:\*([\d.]+))?", tok)
                entries.append((m[1], cls, float(m[3] or 1), topic, bool(m[2])))
        elif section == "verbs":
            forms = line.split()
            for form in forms:
                verb_base.setdefault(form.rstrip("^"), forms[0].rstrip("^"))
            for form, suffix in zip(forms, ("BASE", "3S", "PAST", "ING")):
                primary = form.endswith("^")
                entries.append((form.rstrip("^"), f"{verb_kind}_{suffix}", 1.0, topic, primary))
        elif section == "grammar":
            lhs, spec = line.split(":", 1)
            for frm in lhs.split():
                grammar[frm] = weighted(spec)
        elif section == "pairs":
            a, b, bonus = line.split()
            pairs[(a, b)] = float(bonus)
        elif section == "wants":
            lhs, rhs = line.split(":")
            for verb in lhs.split():
                wants[verb] = [t for t in rhs.split() if t != "-"]
    return topics, entries, aliases, grammar, pairs, wants, verb_base


topics, entries, aliases, grammar, pairs, wants, verb_base = parse(SRC)


def expand(targets, depth=0):
    """Resolve aliases into a {word type: probability} dict for one grammar row."""
    out = defaultdict(float)
    for name, w in targets:
        if name in aliases:
            sub = expand(aliases[name], depth + 1)
            total = sum(sub.values())
            for k, v in sub.items():
                out[k] += w * v / total
        else:
            out[name] += w
    if depth == 0:
        s = sum(out.values())
        out = {k: v / s for k, v in out.items()}
    return out


# ------------------------------------------------------------------ words
words = {}        # word -> {"input": class, "topic": t, "classes": {class: weight}}
for word, cls, weight, topic, primary in entries:
    info = words.setdefault(word, {"input": cls, "topic": topic, "classes": {}, "forced": False})
    if primary and not info["forced"]:
        info["input"], info["forced"] = cls, True
    if info["topic"] is None and topic is not None:
        info["topic"] = topic
    info["classes"].setdefault(cls, weight)          # first listing in a class wins

class_total = defaultdict(float)
for info in words.values():
    for cls, w in info["classes"].items():
        class_total[cls] += w

def p_word_given_class(word, cls):
    w = words[word]["classes"].get(cls, 0.0)
    return w / class_total[cls] if w else 0.0

rows = {frm: expand(t) for frm, t in grammar.items()}
input_classes = sorted({info["input"] for info in words.values()} | {"START", "UNKNOWN"})
missing = [c for c in input_classes if c not in rows]
assert not missing, f"no grammar row for: {missing}"
cap_classes = {c for b in BOUNDARY for c in rows[b]}

def is_punct(word):
    return not word[0].isalnum()

def starts_with_vowel(word):
    return word.lower().startswith(("a", "e", "i", "o", "u", "hour"))


# ------------------------------------------------------------------ tokens
# token = (text, embedding_word or special, output mode)
#   output mode: "lower" (not at sentence start), "cap" (only at sentence start),
#                "both", or None (input only)
SP = "▁"
specials = [("<unk>", "UNKNOWN"), ("<pad>", "START"), ("<s>", "START"),
            ("</s>", "START"), ("<|im_start|>", "START"), ("<|im_end|>", "START")]
tokens = []       # dicts: text, word, special_class, mode, type
for text, cls in specials:
    tokens.append(dict(text=text, word=None, cls=cls, mode="end" if text == "<|im_end|>" else None,
                       type=gguf.TokenType.UNKNOWN if text == "<unk>" else gguf.TokenType.CONTROL))
for role in ("system", "user", "assistant"):
    tokens.append(dict(text=SP + role, word=None, cls="START", mode=None, type=gguf.TokenType.NORMAL))

taken = {t["text"] for t in tokens}
def add_token(text, word, mode):
    if text in taken:
        return
    taken.add(text)
    tokens.append(dict(text=text, word=word, cls=None, mode=mode, type=gguf.TokenType.NORMAL))

for word, info in words.items():
    if is_punct(word):
        add_token(word, word, "both")                 # output: no space before it
        continue
    if word != word.lower():                          # always capitalized: I, LittleBaby
        add_token(SP + word, word, "both")
        continue
    add_token(SP + word, word, "lower")
    if any(c in cap_classes for c in info["classes"]):
        add_token(SP + word[0].upper() + word[1:], word, "cap")
# input spellings: llama.cpp lowercases input and puts punctuation in its own "word"
for word in words:
    if is_punct(word) or word != word.lower():
        add_token(SP + word.lower(), word, None)

tok_id = {t["text"]: i for i, t in enumerate(tokens)}
V = len(tokens)


# ------------------------------------------------------------------ dimensions
K = len(topics)
pair_srcs = sorted({a for a, _ in pairs})
for a, b in pairs:
    assert a in words and b in words, f"pair uses unknown word: {a} {b}"
assert all(info["topic"] in (None, *topics) for info in words.values())

dims = ["CONST"] + [f"class:{c}" for c in input_classes] + [f"pair:{p}" for p in pair_srcs] \
     + ["pair:-"] + [f"topic:{t}" for t in topics] + ["topic:-"] + [f"ctx:{t}" for t in topics] \
     + ["verb_state", "number_state"] + [f"want:{t}" for t in topics] + ["want:-"] \
     + [f"meaning:{t}" for t in topics]
D = 64 * math.ceil(len(dims) / 64)
N_HEAD = D // 64
ix = {name: i for i, name in enumerate(dims)}
print(f"{len(words)} words, {V} tokens, {len(input_classes)} word types, "
      f"{len(pair_srcs)} pair words, {K} topics -> hidden size {D}")


# ------------------------------------------------------------------ embeddings
def wanted_topics(word):
    """Topics of words that fit after this verb (empty for non-verbs)."""
    if word not in verb_base:
        return []
    base = verb_base[word]
    if base in wants:
        return wants[base]
    return [words[word]["topic"]] if words[word]["topic"] else []

for base, ts in wants.items():
    assert base in verb_base, f"@wants names an unknown verb: {base}"
    assert all(t in topics for t in ts), f"@wants names an unknown topic: {ts}"

N_ONES = 5    # every embedding row has exactly five 1s in it (RMSNorm relies on it)

def embedding_dims(t):
    if t["word"] is None:
        return [ix["CONST"], ix[f"class:{t['cls']}"], ix["pair:-"], ix["topic:-"], ix["want:-"]]
    w, info = t["word"], words[t["word"]]
    return [ix["CONST"], ix[f"class:{info['input']}"],
            ix.get(f"pair:{w}", ix["pair:-"]), ix[f"topic:{info['topic'] or '-'}"], ix["want:-"]]

E = np.zeros((V, D), np.float32)
for i, t in enumerate(tokens):
    E[i, embedding_dims(t)] = 1.0
    ts = wanted_topics(t["word"]) if t["word"] else []
    if ts:                               # move the "want" 1 from the blank slot to the topics,
        E[i, ix["want:-"]] = 0.0         # split so the row's size (and RMSNorm) stays the same
        for tname in ts:
            E[i, ix[f"want:{tname}"]] = 1.0 / math.sqrt(len(ts))


# ------------------------------------------------------------------ output matrix
def usable(t, prev_cls):
    mode = t["mode"]
    if mode in ("both", "end"):
        return True
    if mode == "lower":
        return prev_cls not in BOUNDARY
    if mode == "cap":
        return prev_cls in BOUNDARY
    return False

def logprob(t, prev_cls):
    """log P(this token | previous word type), from the hand-written grammar."""
    if not usable(t, prev_cls):
        return NEG
    row = rows[prev_cls]
    if t["mode"] == "end":
        p = row.get("END", 0.0)
    else:
        w = t["word"]
        if prev_cls == "DET_A" and starts_with_vowel(w):
            return NEG
        if prev_cls == "DET_AN" and not starts_with_vowel(w):
            return NEG
        p = sum(row.get(c, 0.0) * p_word_given_class(w, c) for c in words[w]["classes"])
    return max(math.log(p), NEG) if p > 0 else NEG

W = np.zeros((V, D), np.float32)
for i, t in enumerate(tokens):
    for c in input_classes:
        W[i, ix[f"class:{c}"]] = logprob(t, c)
    if t["word"] and words[t["word"]]["topic"] and t["mode"]:
        W[i, ix[f"ctx:{words[t['word']]['topic']}"]] = TOPIC_BONUS
        W[i, ix[f"meaning:{words[t['word']]['topic']}"]] = MEANING_BONUS / MEANING_GAIN

for i, t in enumerate(tokens):          # react to head 3's "one or several" answer
    if not t["word"] or not t["mode"]:
        continue
    classes = words[t["word"]]["classes"]
    # Only push the WRONG form down (by NUMBER_STATE_NATS); never boost the right
    # one, so head 3 can't undo head 2's "this sentence already has a verb".
    # The always-on CONST slot supplies the offset: logit change = half*(answer - 1).
    half = NUMBER_STATE_NATS / 2
    if any(c.endswith("_3S") or c == "BE_IS" for c in classes):        # likes, is
        W[i, ix["number_state"]] = half / NUMBER_STATE_GAIN
        W[i, ix["CONST"]] -= half
    elif any(c in ("BE_ARE", "BE_WERE") for c in classes):            # are, were
        W[i, ix["number_state"]] = -half / NUMBER_STATE_GAIN
        W[i, ix["CONST"]] -= half

for i, t in enumerate(tokens):          # react to head 2's "has a verb" answer
    if not t["word"] or not t["mode"]:
        continue
    classes = words[t["word"]]["classes"]
    if any(c in ENDINGS for c in classes):
        W[i, ix["verb_state"]] = VERB_STATE_NATS / VERB_STATE_GAIN
    elif any(f in c for c in classes for f in FINITE_VERBS):
        W[i, ix["verb_state"]] = -VERB_STATE_NATS / VERB_STATE_GAIN

for (a, b), bonus in pairs.items():
    prev_cls = words[a]["input"]
    for i, t in enumerate(tokens):
        if t["word"] == b and usable(t, prev_cls):
            base = W[i, ix[f"class:{prev_cls}"]]
            W[i, ix[f"pair:{a}"]] = max(base, PAIR_FLOOR) + bonus - base


# ------------------------------------------------------------------ the one transformer block
g = math.sqrt(N_ONES / D)                  # RMSNorm undo: embeddings have exactly five 1s
norm = np.full(D, g, np.float32)
Wq = np.zeros((D, D), np.float32); Wk = np.zeros((D, D), np.float32)
Wv = np.zeros((D, D), np.float32); Wo = np.zeros((D, D), np.float32)
SLOT = 62                                  # slowest-rotating RoPE pair in head 0: ~position-free
Wq[SLOT, ix["CONST"]] = ATTN_FOCUS
for j, tname in enumerate(topics):
    Wk[SLOT, ix[f"topic:{tname}"]] = ATTN_FOCUS    # meaningful words get attention
    Wv[j, ix[f"topic:{tname}"]] = 1.0              # and contribute their topic
    Wo[ix[f"ctx:{tname}"], j] = TOPIC_GAIN

# Head 2 (rows 64..127). RoPE turns each query and key by an angle proportional
# to its position. The query starts 90 degrees ahead of the key, so their match
# is -sin(rate * distance): it falls off steadily with distance, which makes the
# most recent verb-or-start win. A second, non-rotating-ish slot adds a big
# constant for those words, so all other words are ignored.
H2 = 64
rate = 10000.0 ** (-2 * RECENCY_PAIR / 64)
recency = math.sqrt(8 * RECENCY_SLOPE / rate)        # 8 = sqrt(head size) scaling
base = math.sqrt(8 * CANDIDATE_SCORE)
Wq[H2 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency  # the "90 degrees ahead" half
Wq[H2 + SLOT, ix["CONST"]] = base
for c in input_classes:
    signal = 1.0 if c.startswith(VERB_SIGNAL) else -1.0 if c in RESET_SIGNAL else 0.0
    if signal:
        Wk[H2 + 2 * RECENCY_PAIR, ix[f"class:{c}"]] = recency
        Wk[H2 + SLOT, ix[f"class:{c}"]] = base
        Wv[H2, ix[f"class:{c}"]] = signal
Wo[ix["verb_state"], H2] = VERB_STATE_GAIN
# Meaning: head 2 already focuses on the most recent verb (or sentence start, which
# wants nothing), so it can also carry that verb's "wants" topics in spare slots.
for j, tname in enumerate(topics):
    Wv[H2 + 1 + j, ix[f"want:{tname}"]] = 1.0
    Wo[ix[f"meaning:{tname}"], H2 + 1 + j] = MEANING_GAIN

# Head 3 (rows 128..191): same recency trick as head 2, but it looks for the
# most recent subject-like word and passes along singular (+1) or plural (-1).
H3 = 128
Wq[H3 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq[H3 + SLOT, ix["CONST"]] = base
for c in input_classes:                 # sentence starts reset the answer to 0
    signal = 1.0 if c in SINGULAR else -1.0 if c in PLURAL else 0.0
    if signal or c in BOUNDARY:
        Wk[H3 + 2 * RECENCY_PAIR, ix[f"class:{c}"]] = recency
        Wk[H3 + SLOT, ix[f"class:{c}"]] = base
        Wv[H3, ix[f"class:{c}"]] = signal
Wo[ix["number_state"], H3] = NUMBER_STATE_GAIN
N_FF = 64
tensors = {
    "token_embd.weight": E,
    "blk.0.attn_norm.weight": norm,
    "blk.0.attn_q.weight": Wq, "blk.0.attn_k.weight": Wk,
    "blk.0.attn_v.weight": Wv, "blk.0.attn_output.weight": Wo,
    "blk.0.ffn_norm.weight": norm.copy(),
    "blk.0.ffn_gate.weight": np.zeros((N_FF, D), np.float32),
    "blk.0.ffn_up.weight": np.zeros((N_FF, D), np.float32),
    "blk.0.ffn_down.weight": np.zeros((D, N_FF), np.float32),
    "output_norm.weight": norm.copy(),
    "output.weight": W,
}


# ------------------------------------------------------------------ write GGUF
CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
n_params = sum(t.size for t in tensors.values())
size_label = f"{n_params / 1e6:.1f}M" if n_params >= 1e6 else f"{round(n_params / 1e3)}K"
# llama.cpp file naming convention: <BaseName>-<SizeLabel>-<Version>-<Encoding>.gguf
OUT = f"models/{BASENAME}-{size_label}-v{VERSION}-F16.gguf"
os.makedirs("models", exist_ok=True)
w = gguf.GGUFWriter(OUT, arch="llama")
w.add_name(f"{BASENAME} v{VERSION} {size_label}")
w.add_basename(BASENAME)
w.add_version(f"v{VERSION}")
w.add_size_label(size_label)
w.add_description("Hand-written word model: weights calculated from littlebaby_english.txt, no training.")
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
w.add_vocab_size(V)
w.add_context_length(2048)
w.add_embedding_length(D)
w.add_block_count(1)
w.add_feed_forward_length(N_FF)
w.add_head_count(N_HEAD)
w.add_head_count_kv(N_HEAD)
w.add_rope_dimension_count(64)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-6)
w.add_tokenizer_model("bert")                  # word-level tokenizer (WordPiece)
w.add_token_list([t["text"] for t in tokens])
w.add_token_types([t["type"] for t in tokens])
w.add_token_scores([0.0] * V)
w.add_unk_token_id(tok_id["<unk>"])
w.add_pad_token_id(tok_id["<pad>"])
w.add_mask_token_id(tok_id["<pad>"])
w.add_bos_token_id(tok_id["<s>"])
w.add_sep_token_id(tok_id["</s>"])
w.add_eos_token_id(tok_id["<|im_end|>"])
w.add_add_bos_token(False)
w.add_add_eos_token(False)
w.add_bool(gguf.Keys.Tokenizer.ADD_SEP, False)
w.add_chat_template(CHATML)
for name, data in tensors.items():
    w.add_tensor(name, data if data.ndim == 1 else data.astype(np.float16))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

print(f"wrote {OUT}: {n_params:,} parameters")
