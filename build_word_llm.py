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
  * Head 4 remembers whether the current sentence opened like a question, so it
    ends in "?". Head 5 remembers how the last sentence opened; at the start of a
    reply, the feed-forward layer turns "the user asked a yes/no question" into
    "start with Yes or No".
  * Head 8 remembers the last few words of the reply (by fingerprint) and pushes
    them down, so it doesn't repeat itself. Head 9 remembers every content word
    in the conversation and pushes those up, so it can echo the user's words.
  * Layer 2 builds on layer 1: head 10 (layer 1) marks the user's turn, and layer
    2 finds the user's verb and noun, then cues them in order in the reply:
    "Do you like music?" -> "Yes! I like music."
  * After a form of "be", the feed-forward layer prefers words that match the
    subject's topic ("the dog is a puppy", not "the dog is a party"). It
    multiplies head 2's "the verb is be" by head 3's "subject's topic".

Usage:  .venv/bin/python build_word_llm.py
"""
import hashlib
import math
import os
import re
from collections import defaultdict

import numpy as np
import gguf

SRC = "littlebaby_english.txt"
BASENAME, VERSION = "LittleBaby", "6.0"   # bump MAJOR for new network design, MINOR for lexicon/tuning
BOUNDARY = {"START", "PERIOD", "EXCL", "QMARK"}   # a capital letter comes next
NEG = -30.0          # "never": a logit this low is effectively probability 0
PAIR_FLOOR = -4.0    # a listed pair is allowed even if the grammar forbids it
TOPIC_NATS = 3.0     # log-units boost for words on the conversation's topic
TOPIC_GAIN = 0.2     # how strongly attention writes the topic mix
ATTN_FOCUS = 11.0    # attention query/key size: focus on meaningful words

# All *_GAIN values are deliberately small (0.2): each attention/FFN signal adds
# to the hidden vector, and the final RMSNorm would otherwise shrink every logit.
# Readers divide by the gain, so the size of each effect is unchanged.

# Head 2: "does the current sentence have a verb yet?"
VERB_SIGNAL = ("VT_", "VI_", "VL_", "BE_", "MODAL", "DO_Q", "INTERJ")   # +1: has its verb
RESET_SIGNAL = {"PERIOD", "EXCL", "QMARK", "START", "SUB"}                 # -1: new clause
FINITE_VERBS = ("_3S", "_PAST", "BE_", "MODAL")      # damped once the sentence has a verb
ENDINGS = {"PERIOD", "EXCL", "QMARK"}                # boosted once the sentence has a verb
VERB_STATE_GAIN = 0.2    # how strongly head 2 writes its +1/-1 answer
VERB_STATE_NATS = 1.5    # how much that answer shifts word choice (log units)
RECENCY_PAIR = 25        # RoPE pair: rotates 0.00075 rad/word, so ~2000 words fit in 90 degrees
RECENCY_SLOPE = 6.0      # attention score lost per word of distance
CANDIDATE_SCORE = 500.0  # heads 2 and 3 ignore words they are not looking for

MEANING_GAIN = 0.2       # how strongly head 2 writes the verb's "wants" topic
MEANING_BONUS = 2.5      # log-units boost for words the most recent verb wants

# "is/are" sentences: after a form of "be", prefer words matching the subject's topic
BE_GAIN = 0.2            # head 2 also reports "the verb it found is a form of be"
SUBJECT_GAIN = 0.2       # head 3 also reports the subject's topic
PREDICATE_GAIN = 0.2     # the feed-forward layer writes "be AND subject topic" here
PREDICATE_BONUS = 2.0    # log-units boost for words matching the subject after "be"
FFN_GATE = 12.0          # gate sharpness: silu(+6) ~ 6 (on), silu(-6) ~ 0 (off)

# Questions. Head 4: does the current sentence open like a question?
# Heads 5-7, about the last sentence (e.g. the user's question): did it contain a
# question word, did it contain a helper verb, and did it end in "?"
QUESTION_OPENERS = ("WH", "DO_Q", "BE_", "MODAL")
YES_NO_OPENERS = ("DO_Q", "BE_", "MODAL")
QUESTION_GAIN = 0.2
QMARK_BONUS = 3.0        # "?" boost when the sentence opened like a question
QMARK_OFFSET = 1.0       # "?" damping when it didn't
FULLSTOP_DAMP = 2.5      # "." and "!" damping when it did
REPLY_GAIN = 0.2
YES_NO_BONUS = 6.0       # "Yes"/"No" boost at the start of a reply to a yes/no question
WH_BONUS = 2.5           # "I"/"My"/"It" boost at the start of a reply to a what/how question
YES_NO_WORDS = {"yes", "no", "yeah", "sure", "nope", "yep", "okay"}
WH_REPLY_WORDS = {"I"}
N_HEAD_MIN = 10          # heads in use per layer; hidden size is at least 64 per head

# Word fingerprints: a fixed 32-number code per content word, computed from its
# spelling (like a barcode). Two different words' codes barely overlap, so a head
# can collect codes and the output can check "is this the same word?"
FP = 32
FP_CLASSES = ("NOUN_", "ADJ", "VT_", "VI_", "VL_", "NAME")
REPEAT_NATS = 7.0        # head 8: push down words used in the last few words of the reply
REPEAT_SLOPE = 0.7       # attention lost per word of distance (looks back ~3-5 words)
COPY_NATS = 4.0          # head 9: push up words used anywhere in the conversation
MEMORY_GAIN = 0.2

# Meaning features: nouns have properties (alive, food, thing, place...), verbs say
# which properties their object needs. Head 2 carries the needs of the verb it found.
NEED_GAIN = 0.2

# Layer 2: reply patterns. Head 10 (layer 1) marks the user's turn. In layer 2, one
# head finds the user's most recent verb and one their most recent noun (combining
# "is a verb" with layer 1's "in the user's turn"); the layer-2 feed-forward then
# cues that exact verb after "I"/"we"/"you" and that exact noun after a verb or "the".
TURN_GAIN = 0.2
USER_GAIN = 0.2
CUE_GAIN = 0.2
CUE_NATS = 5.0           # log-units boost for the user's own verb/noun in the right slot
SUBJ_GAIN = 0.2
SUBJ_NATS = 2.5          # A: verbs whose subject requirement fits the sentence's subject
PRED_GAIN = 0.2
PRED_NATS = 3.0          # B: after "is/am/are", adjectives that can describe the subject
PRED_NOUN_NATS = 1.5     #    ...and nouns of the same kind ("the dog is an animal")
ADJ_NATS = 2.5           # B: right after an adjective, nouns it can describe
OUTPUT_SCALE = 1.4       # every final score x1.4: a built-in lower temperature, so the
                         # intended word (already on top) wins more often over the long tail
CAT_NATS = 2.5           # nouns of the same kind as the user's noun ("What color...?" -> blue)
ADJ_DAMP = 1.0           #    ...and nouns it can't, down (keeps total noun odds about level)
KIND_NATS = {"greet_start": 7, "bye_start": 9, "bye_end": 6, "thanks_start": 8, "thanks_you": 6,
             "thanks_are": 8, "iam_start": 5, "iam_I": 6, "feel_good": 4, "who_am": 7,
             "name_start": 6, "wh_like": 6,
             "reply_end": 3.5, "your_start": 7, "the_start": 6, "compliment": 3, "stmt_is": 5, "bye_punct": 4,
             "sorry_am": 7, "hooray_start": 6}   # C/D: everyday replies (log-units)
VERB_SLOT_DAMP = 4.0     # in that verb slot, push "am"/"was"/"can"... down by this much
OBJECT_END_NATS = 3.0    # after a noun that completes a verb's sentence, prefer "." / "!"
OBJECT_END_VERB_DAMP = 3.0   # ...and push verbs down there
YES_THEN_I_NATS = 3.0    # after "Yes!" / "Okay." in a reply, prefer going on with "I"
SAID_NATS = 8.0          # layer-2 head 5: push down words already said anywhere in this reply
NEG_DO_NATS = 8.0        # after "No!": "I" -> "do" -> "not" -> the user's verb
NEG_NOT_NATS = 3.0
NEED_NATS = 3.5          # log-units boost for nouns having a property the verb needs
IRREGULAR_PLURALS = {"mice": "mouse", "geese": "goose", "teeth": "tooth", "feet": "foot",
                     "children": "child", "people": "person", "leaves": "leaf", "shelves": "shelf"}

# Head 3: "is the most recent subject one thing (+1) or several (-1)?"
SINGULAR = {"PRON_3S", "NOUN_SG", "NOUN_MASS", "NAME"}
PLURAL = {"PRON_PL", "PRON_I", "NOUN_PL"}     # "I" takes plural verb forms: I like
NUMBER_STATE_GAIN = 0.2
NUMBER_STATE_NATS = 3.0  # how hard verbs are pushed to agree (log units)


# ------------------------------------------------------------------ parse
def parse(path):
    topics, entries, aliases, grammar, pairs, wants, verb_base = [], [], {}, {}, {}, {}, {}
    defaults, features, needs, requests = {}, defaultdict(set), {}, set()
    more = {"subjects": {}, "describe_defaults": {}, "describes": {}, "feeling_good": [],
            "sad_words": [], "glad_words": [], "compliments": []}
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
        elif line.startswith(("@defaults", "@features", "@needs", "@subjects",
                              "@describe_defaults", "@describes")):
            section = line[1:]
        elif line.startswith(("@feeling_good", "@sad_words", "@glad_words", "@compliments")):
            more[line[1:].split(":")[0]] = line.split(":", 1)[1].split()
        elif line.startswith("@requests"):
            requests.update(line.split(":", 1)[1].split())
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
        elif section in ("defaults", "features", "needs"):
            lhs, rhs = line.split(":")
            if section == "defaults":
                defaults[lhs.strip()] = rhs.split()
            elif section == "features":
                for word in rhs.split():
                    features[word].add(lhs.strip())
            else:
                for verb in lhs.split():
                    needs[verb] = rhs.split()
        elif section in ("subjects", "describe_defaults", "describes"):
            lhs, rhs = line.split(":")
            for key in lhs.split():
                more[section][key] = [f for f in rhs.split() if f != "-"]
    return topics, entries, aliases, grammar, pairs, wants, verb_base, defaults, features, needs, requests, more


topics, entries, aliases, grammar, pairs, wants, verb_base, defaults, features, needs, requests, more = parse(SRC)
for verb in requests:     # "tell me about...": a request verb is marked through its needs
    needs[verb] = needs.get(verb, []) + ["request"]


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

def singular(word):
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    for suffix, repl in (("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(suffix) and word[: -len(suffix)] + repl in words:
            return word[: -len(suffix)] + repl
    return word

def noun_features(word):
    """Properties of a noun: lists it (or its singular) appears in, else its topic's defaults."""
    if not any(c.startswith("NOUN_") for c in words[word]["classes"]):
        return set()
    listed = features.get(word, set()) | features.get(singular(word), set())
    return listed or set(defaults.get(words[word]["topic"], []))

PERSON_PRONOUNS = {"I", "you", "we", "they", "he", "she", "everyone"}

def subject_props(word):
    """What a word is, when it's a subject: a noun's properties, or person for I/you/we..."""
    if word in PERSON_PRONOUNS or "NAME" in words[word]["classes"]:
        return {"alive", "person"}
    return noun_features(word)

def describes(word):
    """What an adjective can describe ([] = anything)."""
    if "ADJ" not in words[word]["classes"]:
        return []
    if word in more["describes"]:
        return more["describes"][word]
    return more["describe_defaults"].get(words[word]["topic"], [])

def subject_needs(word):
    """What a verb's subject should be (None = anything); default: something alive."""
    base = verb_base.get(word)
    if base is None:
        return None
    return more["subjects"].get(base, ["alive"]) or None

for key in more["describes"]:
    assert key in words and "ADJ" in words[key]["classes"], f"@describes: not an adjective: {key}"
for key in more["subjects"]:
    assert key in verb_base, f"@subjects: unknown verb: {key}"
for lst in ("feeling_good", "sad_words", "glad_words", "compliments"):
    for key in more[lst]:
        assert key in words, f"@{lst}: unknown word: {key}"

SEM = sorted({f for fs in features.values() for f in fs} | {f for fs in defaults.values() for f in fs}
             | ({"request"} if requests else set()))
for word in features:
    assert word in words, f"@features lists an unknown word: {word}"
for fs in list(more["subjects"].values()) + list(more["describes"].values()) + list(more["describe_defaults"].values()):
    assert all(f in SEM for f in fs), f"unknown property in {fs}"
for verb, fs in needs.items():
    assert verb in verb_base, f"@needs lists an unknown verb: {verb}"
    assert all(f in SEM for f in fs), f"@needs uses an unknown property: {fs}"

def is_punct(word):
    return not word[0].isalnum()

def starts_with_vowel(word):
    """Vowel *sound*, for "a" vs "an": an hour, an honest; a unicorn, a uniform."""
    w = word.lower()
    if w.startswith(("hour", "honest")):
        return True
    if w.startswith(("uni", "use", "usu", "eu", "one")):
        return False
    return w.startswith(("a", "e", "i", "o", "u"))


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
    tokens.append(dict(text=SP + role, word=None, cls="START", mode=None, type=gguf.TokenType.NORMAL,
                       role=role))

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
     + [f"meaning:{t}" for t in topics] + ["be_state"] + [f"subject:{t}" for t in topics] \
     + [f"predicate:{t}" for t in topics] + ["initial:yes", "initial:no"] \
     + ["question_state", "last_wh", "last_helper", "last_qmark", "reply_yes_no", "reply_wh"] \
     + [f"fp:{n}" for n in range(FP)] + ["fp:-"] + [f"recent:{n}" for n in range(FP)] \
     + [f"convo:{n}" for n in range(FP)] + [f"needs:{f}" for f in SEM] + ["needs:-"] \
     + [f"need_ctx:{f}" for f in SEM] \
     + ["role:user", "role:other", "in_user"] \
     + [f"user_verb:{n}" for n in range(FP)] + ["user_verb_found"] \
     + [f"user_noun:{n}" for n in range(FP)] + ["user_noun_found"] + [f"cue:{n}" for n in range(FP)] \
     + ["verb_slot", "prev_interj", "object_done", "after_interj"] \
     + [f"said:{n}" for n in range(FP)] + ["neg_state", "neg_do", "neg_not", "neg_adj"] \
     + [f"prop:{f}" for f in SEM] + ["prop:-"] + [f"subj_prop:{f}" for f in SEM] + ["subj_present"] \
     + [f"pred_prop:{f}" for f in SEM] + ["pred_present"] \
     + ["k_greet", "k_how", "k_thanks", "k_bye", "k_name", "k_who"] + list(KIND_NATS) \
     + [f"uncopy:{n}" for n in range(FP)] + ["adj_end", "after_be"] \
     + ["val:sad", "val:glad", "k_my", "k_sad", "k_glad"] + [f"user_noun_prop:{f}" for f in SEM]
D = 64 * max(math.ceil(len(dims) / 64), N_HEAD_MIN)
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

N_ONES = 9    # every embedding row has length sqrt(9): nine unit-length features

def fingerprint(word):
    """Fixed +-1/sqrt(FP) code from the word's spelling (case-insensitive)."""
    bits = hashlib.sha256(word.lower().encode()).digest()
    return np.array([1.0 if bits[n // 8] >> (n % 8) & 1 else -1.0 for n in range(FP)]) / math.sqrt(FP)

def has_fingerprint(word):
    return any(c.startswith(FP_CLASSES) for c in words[word]["classes"])

def embedding_dims(t):
    if t["word"] is None:   # chat role words use their (otherwise empty) pair slot to say which role
        slot = {"user": "role:user", "assistant": "role:other", "system": "role:other"}.get(t.get("role"), "pair:-")
        return [ix["CONST"], ix[f"class:{t['cls']}"], ix[slot], ix["topic:-"], ix["want:-"]]
    w, info = t["word"], words[t["word"]]
    return [ix["CONST"], ix[f"class:{info['input']}"],
            ix.get(f"pair:{w}", ix["pair:-"]), ix[f"topic:{info['topic'] or '-'}"], ix["want:-"]]

E = np.zeros((V, D), np.float32)
for i, t in enumerate(tokens):
    E[i, embedding_dims(t)] = 1.0
    E[i, ix["initial:yes" if t["mode"] == "cap" else "initial:no"]] = 1.0   # sentence-start spelling?
    if t["word"] and has_fingerprint(t["word"]):
        E[i, ix["fp:0"]:ix["fp:0"] + FP] = fingerprint(t["word"])
    else:
        E[i, ix["fp:-"]] = 1.0
    props = sorted(subject_props(t["word"])) if t["word"] else []
    if props:                                 # what this word is, if it's the subject
        for f in props:
            E[i, ix[f"prop:{f}"]] = 1.0 / math.sqrt(len(props))
    elif t["word"] in more["sad_words"]:     # how the user feels (adjectives have no props)
        E[i, ix["val:sad"]] = 1.0
    elif t["word"] in more["glad_words"]:
        E[i, ix["val:glad"]] = 1.0
    else:
        E[i, ix["prop:-"]] = 1.0
    need = (needs.get(verb_base[t["word"]], []) if t["word"] in verb_base else describes(t["word"])) \
        if t["word"] else []
    if need:                                  # what this verb's object / adjective's noun should be
        for f in need:
            E[i, ix[f"needs:{f}"]] = 1.0 / math.sqrt(len(need))
    else:
        E[i, ix["needs:-"]] = 1.0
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
        W[i, ix[f"ctx:{words[t['word']]['topic']}"]] = TOPIC_NATS / TOPIC_GAIN
        W[i, ix[f"meaning:{words[t['word']]['topic']}"]] = MEANING_BONUS / MEANING_GAIN
        W[i, ix[f"predicate:{words[t['word']]['topic']}"]] = PREDICATE_BONUS / PREDICATE_GAIN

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

for i, t in enumerate(tokens):          # react to the question signals
    if not t["word"] or not t["mode"]:
        continue
    classes = words[t["word"]]["classes"]
    if "QMARK" in classes:
        W[i, ix["question_state"]] = QMARK_BONUS / QUESTION_GAIN
        W[i, ix["CONST"]] -= QMARK_OFFSET
    elif "PERIOD" in classes or "EXCL" in classes:
        W[i, ix["question_state"]] = -FULLSTOP_DAMP / QUESTION_GAIN
    if t["mode"] in ("cap", "both") and t["word"].lower() in YES_NO_WORDS:
        W[i, ix["reply_yes_no"]] = YES_NO_BONUS / REPLY_GAIN
    if t["mode"] in ("cap", "both") and t["word"] in WH_REPLY_WORDS:
        W[i, ix["reply_wh"]] = WH_BONUS / REPLY_GAIN

def unit_vec(fs):
    return {f: 1.0 / math.sqrt(len(fs)) for f in fs}

KIND_TOKENS = {
    "greet_start": [(w, ("cap", "both")) for w in ("hello", "hi")],
    "bye_start": [(w, ("cap", "both")) for w in ("bye", "goodbye")],
    "thanks_start": [("you", ("cap", "both"))], "thanks_you": [("are", ("lower", "both"))],
    "thanks_are": [("welcome", ("lower", "both"))], "iam_start": [("I", ("cap", "both"))],
    "iam_I": [("am", ("lower", "both"))],
    "feel_good": [(w, ("lower", "both")) for w in more["feeling_good"]],
    "who_am": [("LittleBaby", ("cap", "both", "lower"))], "name_start": [("my", ("cap", "both"))],
    "wh_like": [("like", ("lower", "both"))],
    "your_start": [("your", ("cap", "both"))], "the_start": [("the", ("cap", "both"))],
    "compliment": [(w, ("lower", "both")) for w in more["compliments"]],
    "sorry_am": [("sorry", ("lower", "both"))],
    "hooray_start": [(w, ("cap", "both")) for w in ("hooray", "yay")],
    "stmt_is": [(w, ("lower", "both")) for w in ("is", "are")],
    "bye_punct": [(w, ("lower", "both")) for w in ("!", ".")],
}
for i, t in enumerate(tokens):          # A, B, C, D reactions
    if t["mode"] == "end":
        W[i, ix["bye_end"]] = KIND_NATS["bye_end"] / CUE_GAIN
        W[i, ix["reply_end"]] = KIND_NATS["reply_end"] / CUE_GAIN
    if not t["word"] or not t["mode"]:
        continue
    w, classes = t["word"], words[t["word"]]["classes"]
    sn = subject_needs(w)                    # A: does the subject fit this verb?
    if sn:
        for f, v in unit_vec(sn).items():
            W[i, ix[f"subj_prop:{f}"]] = SUBJ_NATS / 0.85 * v / SUBJ_GAIN
    elif w in verb_base or any(c.startswith(("BE_", "MODAL", "DO_Q")) for c in classes):
        W[i, ix["subj_present"]] = SUBJ_NATS / SUBJ_GAIN       # verbs that take any subject
    if "ADJ" in classes:                      # B: after "be", can it describe the subject?
        d = describes(w)
        if d:
            for f, v in unit_vec(d).items():
                W[i, ix[f"pred_prop:{f}"]] = PRED_NATS / 0.85 * v / PRED_GAIN
        else:
            W[i, ix["pred_present"]] = PRED_NATS / PRED_GAIN
    nf = noun_features(w)
    if nf:
        for f, v in unit_vec(sorted(nf)).items():
            W[i, ix[f"pred_prop:{f}"]] = PRED_NOUN_NATS / 0.85 * v / PRED_GAIN
            W[i, ix[f"needs:{f}"]] = ADJ_NATS / 0.85 * v      # right after an adjective/verb
            W[i, ix[f"user_noun_prop:{f}"]] = CAT_NATS / 0.85 * v / USER_GAIN   # same kind as theirs
    if any(c.startswith("NOUN_") for c in classes):    # ...and nouns that don't fit, down
        for f in SEM:
            if f not in nf:
                W[i, ix[f"needs:{f}"]] -= ADJ_DAMP
        W[i, ix["adj_end"]] = -3.0 / CUE_GAIN
    if "PERIOD" in classes or "EXCL" in classes:
        W[i, ix["adj_end"]] = 4.0 / CUE_GAIN
    for dim, toks in KIND_TOKENS.items():
        if any(w == tw and t["mode"] in modes for tw, modes in toks):
            W[i, ix[dim]] = KIND_NATS[dim] / CUE_GAIN

for i, t in enumerate(tokens):          # react to what the most recent verb needs
    if t["word"] and t["mode"]:
        for f in noun_features(t["word"]):
            W[i, ix[f"need_ctx:{f}"]] = NEED_NATS / NEED_GAIN

for i, t in enumerate(tokens):          # react to layer 2's cue (the user's verb/noun)
    if t["word"] and t["mode"] and has_fingerprint(t["word"]):
        # verbs only get cued in the verb slot, where every verb is damped first,
        # so their cue is larger by the same amount: the user's verb nets +CUE_NATS
        boost = CUE_NATS + (VERB_SLOT_DAMP if t["word"] in verb_base else 0.0)
        W[i, ix["cue:0"]:ix["cue:0"] + FP] = boost / CUE_GAIN * fingerprint(t["word"])
        if t["word"] not in verb_base:      # the what/who copy cancellation is for nouns only
            W[i, ix["uncopy:0"]:ix["uncopy:0"] + FP] = CUE_NATS / CUE_GAIN * fingerprint(t["word"])

for i, t in enumerate(tokens):          # in the user-verb slot, "am"/"was"/"can" step aside
    if t["word"] and t["mode"] and (t["word"] in verb_base or
                                    any(c.startswith(("BE_", "MODAL")) for c in words[t["word"]]["classes"])):
        W[i, ix["verb_slot"]] = -VERB_SLOT_DAMP / CUE_GAIN   # every verb steps aside...

for i, t in enumerate(tokens):          # react to "object done" and "after Yes!"
    if t["mode"] and t["word"] and ("PERIOD" in words[t["word"]]["classes"] or "EXCL" in words[t["word"]]["classes"]):
        W[i, ix["object_done"]] = OBJECT_END_NATS / CUE_GAIN
    if t["word"] and t["mode"] and t["word"] in verb_base:
        W[i, ix["object_done"]] = -OBJECT_END_VERB_DAMP / CUE_GAIN
    if t["word"] == "I" and t["mode"] in ("cap", "both"):
        W[i, ix["after_interj"]] = YES_THEN_I_NATS / CUE_GAIN

for i, t in enumerate(tokens):          # react to "said in this reply" and negative mode
    if t["word"] and t["mode"] and has_fingerprint(t["word"]):
        W[i, ix["said:0"]:ix["said:0"] + FP] = -SAID_NATS / MEMORY_GAIN * fingerprint(t["word"])
    if t["word"] == "do" and t["mode"] in ("lower", "both"):
        W[i, ix["neg_do"]] = NEG_DO_NATS / CUE_GAIN
    elif t["word"] and t["mode"] and any(c.startswith(("BE_", "MODAL")) for c in words[t["word"]]["classes"]):
        W[i, ix["neg_do"]] = -3.0 / CUE_GAIN        # "No! I am..." steps aside for "I do not"
    if t["word"] and t["mode"] and "ADJ" in words[t["word"]]["classes"]:
        W[i, ix["neg_adj"]] = -4.0 / CUE_GAIN
    if t["word"] == "not" and t["mode"] in ("lower", "both"):
        W[i, ix["neg_not"]] = NEG_NOT_NATS / CUE_GAIN

for i, t in enumerate(tokens):          # react to heads 8 and 9 (word memory)
    if t["word"] and t["mode"] and has_fingerprint(t["word"]):
        code = fingerprint(t["word"])
        W[i, ix["recent:0"]:ix["recent:0"] + FP] = -REPEAT_NATS / MEMORY_GAIN * code
        W[i, ix["convo:0"]:ix["convo:0"] + FP] = COPY_NATS / MEMORY_GAIN * code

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
BE_SLOT = H2 + 1 + K                    # ...and whether that verb is a form of "be"
for c in input_classes:
    if c.startswith("BE_"):
        Wv[BE_SLOT, ix[f"class:{c}"]] = 1.0
Wo[ix["be_state"], BE_SLOT] = BE_GAIN
for j, f in enumerate(SEM):             # ...and what that verb's object needs
    Wv[BE_SLOT + 1 + j, ix[f"needs:{f}"]] = 1.0
    Wo[ix[f"need_ctx:{f}"], BE_SLOT + 1 + j] = NEED_GAIN
assert BE_SLOT + len(SEM) < H2 + 64, "head 2 is out of value slots"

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
for j, tname in enumerate(topics):      # head 3 also carries the subject's topic
    Wv[H3 + 1 + j, ix[f"topic:{tname}"]] = 1.0
    Wo[ix[f"subject:{tname}"], H3 + 1 + j] = SUBJECT_GAIN
for j, f in enumerate(SEM):             # ...what the subject is (A)
    Wv[H3 + 1 + K + j, ix[f"prop:{f}"]] = 1.0
    Wo[ix[f"subj_prop:{f}"], H3 + 1 + K + j] = SUBJ_GAIN
SUBJ_PRESENT_SLOT = H3 + 1 + K + len(SEM)
for c in input_classes:                 # ...and whether there is one
    if c in SINGULAR or c in PLURAL:
        Wv[SUBJ_PRESENT_SLOT, ix[f"class:{c}"]] = 1.0
Wo[ix["subj_present"], SUBJ_PRESENT_SLOT] = SUBJ_GAIN
assert SUBJ_PRESENT_SLOT < H3 + 64, "head 3 is out of value slots"

# Head 4 (rows 192..255): most recent sentence-start word or sentence end.
# A sentence-start word that opens a question ("What", "Do", "Are") -> 1.
H4 = 192
def recency_head(h, key_dims, values):
    """Wire head h to find the most recent token having any of key_dims."""
    Wq[h + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
    Wq[h + SLOT, ix["CONST"]] = base
    for d in key_dims:
        Wk[h + 2 * RECENCY_PAIR, ix[d]] = recency
        Wk[h + SLOT, ix[d]] = base
    for slot, d, val in values:
        Wv[h + slot, ix[d]] = val

opener = [f"class:{c}" for c in input_classes if c.startswith(QUESTION_OPENERS)]
recency_head(H4, ["initial:yes"] + [f"class:{c}" for c in ("PERIOD", "EXCL", "QMARK", "START")],
             [(0, d, 1.0) for d in opener])
Wo[ix["question_state"], H4] = QUESTION_GAIN

# Heads 5-7 look back past the last "." or "!" but NOT past "?", so right after
# a question they describe that question. (User text arrives lowercased, so they
# can't rely on capitalized sentence-start words like head 4 does.)
ENDS = [f"class:{c}" for c in ("PERIOD", "EXCL")]
H5, H6, H7 = 256, 320, 384
recency_head(H5, ["class:WH"] + ENDS, [(0, "class:WH", 1.0)])           # "what", "how"...
helpers = [f"class:{c}" for c in input_classes if c.startswith(YES_NO_OPENERS)]
recency_head(H6, helpers + ENDS, [(0, d, 1.0) for d in helpers])        # "do", "are", "can"...
recency_head(H7, ENDS + ["class:QMARK"], [(0, "class:QMARK", 1.0)])     # ended in "?"
Wo[ix["last_wh"], H5] = QUESTION_GAIN
Wo[ix["last_helper"], H6] = QUESTION_GAIN
Wo[ix["last_qmark"], H7] = QUESTION_GAIN

# Head 8 (rows 448..511): the last few fingerprinted words, recent ones weighted
# most (gentle recency slope). Reply starts are also targets but carry no code, so
# at the start of a reply the user's own words aren't counted as "just said".
H8 = 448
soft = math.sqrt(8 * REPEAT_SLOPE / rate)
Wq[H8 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = soft
Wq[H8 + SLOT, ix["CONST"]] = base
for d, sign in (("CONST", 1.0), ("fp:-", -1.0), ("class:START", 1.0)):   # fingerprinted, or a start
    Wk[H8 + 2 * RECENCY_PAIR, ix[d]] = sign * soft
    Wk[H8 + SLOT, ix[d]] = sign * base
for n in range(FP):
    Wv[H8 + n, ix[f"fp:{n}"]] = 1.0
    Wo[ix[f"recent:{n}"], H8 + n] = MEMORY_GAIN

# Head 9 (rows 512..575): like head 1 (ignores position), averages the
# fingerprints of every content word in the conversation.
H9 = 512
Wq[H9 + SLOT, ix["CONST"]] = ATTN_FOCUS
Wk[H9 + SLOT, ix["CONST"]] = ATTN_FOCUS
Wk[H9 + SLOT, ix["fp:-"]] = -ATTN_FOCUS
for n in range(FP):
    Wv[H9 + n, ix[f"fp:{n}"]] = 1.0
    Wo[ix[f"convo:{n}"], H9 + n] = MEMORY_GAIN

# Head 10 (rows 576..639): most recent chat role word; 1 if it was "user".
H10 = 576
recency_head(H10, ["role:user", "role:other"], [(0, "role:user", 1.0)])
Wo[ix["in_user"], H10] = TURN_GAIN

# Feed-forward layer: one unit per topic computes "verb is be" AND "subject is
# about this topic". SwiGLU multiplies silu(gate) by up: the gate is sharply on
# only when the be-signal is present, and up carries the subject's topic.
N_FF = 160
Fg = np.zeros((N_FF, D), np.float32); Fu = np.zeros((N_FF, D), np.float32)
Fd = np.zeros((D, N_FF), np.float32)
for j, tname in enumerate(topics):
    Fg[j, ix["be_state"]] = FFN_GATE / BE_GAIN
    Fg[j, ix["CONST"]] = -FFN_GATE / 2
    Fu[j, ix[f"subject:{tname}"]] = 1.0 / SUBJECT_GAIN
    Fd[ix[f"predicate:{tname}"], j] = PREDICATE_GAIN / (FFN_GATE / 2)
# B: one unit per property: "verb is be" AND "the subject has this property".
PRED_UNITS = K + 2
for n, (src, dst) in enumerate([(f"subj_prop:{f}", f"pred_prop:{f}") for f in SEM]
                               + [("subj_present", "pred_present")]):
    j = PRED_UNITS + n
    Fg[j, ix["be_state"]] = FFN_GATE / BE_GAIN
    Fg[j, ix["CONST"]] = -FFN_GATE / 2
    Fu[j, ix[src]] = 1.0 / SUBJ_GAIN
    Fd[ix[dst], j] = PRED_GAIN / (FFN_GATE / 2)
assert PRED_UNITS + len(SEM) + 1 <= N_FF
# A applies only before the sentence has its verb: once head 2 says "has a verb",
# these units write the exact negative of the subject signal (same slots, so the
# predicate units above, which read the pre-FFN values, are unaffected).
FIT_UNITS = PRED_UNITS + len(SEM) + 1
for n, d in enumerate([f"subj_prop:{f}" for f in SEM] + ["subj_present"]):
    j = FIT_UNITS + n
    Fg[j, ix["verb_state"]] = FFN_GATE / 2 / VERB_STATE_GAIN
    Fu[j, ix[d]] = 1.0
    Fd[ix[d], j] = -1.0 / (FFN_GATE / 2)
assert FIT_UNITS + len(SEM) + 1 <= N_FF
# Two more units, used as AND/NOT gates (a threshold inside silu, up fixed at 1):
#   yes/no reply: previous token starts the reply AND last ended in "?" AND had a
#                 helper verb AND NOT a question word
#   what reply:   previous token starts the reply AND last ended in "?" AND had a question word
q = 1.0 / QUESTION_GAIN
units = [("reply_yes_no", {"class:START": 1, "last_qmark": q, "last_helper": q, "last_wh": -2 * q}, 2.5),
         ("reply_wh", {"class:START": 1, "last_qmark": q, "last_wh": q}, 2.5)]
for j, (reply, inputs, threshold) in enumerate(units, start=K):
    for d, wgt in inputs.items():
        Fg[j, ix[d]] = FFN_GATE * wgt
    Fg[j, ix["CONST"]] = -FFN_GATE * threshold
    Fu[j, ix["CONST"]] = 1.0
    Fd[ix[reply], j] = REPLY_GAIN / (FFN_GATE / 2)
# ------------------------------------------------------------------ layer 2
# Its inputs are layer 1's outputs, which is what makes combinations possible:
# "a verb" (from the embedding) AND "in the user's turn" (computed by head 10).
Wq2 = np.zeros((D, D), np.float32); Wk2 = np.zeros((D, D), np.float32)
Wv2 = np.zeros((D, D), np.float32); Wo2 = np.zeros((D, D), np.float32)
Fg2 = np.zeros((N_FF, D), np.float32); Fu2 = np.zeros((N_FF, D), np.float32)
Fd2 = np.zeros((D, N_FF), np.float32)
VERBS = [f"class:{c}" for c in input_classes if c.startswith(("VT_", "VI_", "VL_"))]
NOUNS = [f"class:{c}" for c in input_classes if c.startswith("NOUN_")]

def user_word_head(h, kind_dims, out_prefix):
    """Layer-2 head: most recent token that is of this kind AND in the user's turn.
    Each half of the requirement gives half the score, so only both together win."""
    half_rec, half_base = recency / math.sqrt(2), base / math.sqrt(2)
    Wq2[h + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
    Wq2[h + SLOT, ix["CONST"]] = base
    for d in kind_dims:
        Wk2[h + 2 * RECENCY_PAIR, ix[d]] = half_rec / math.sqrt(2)
        Wk2[h + SLOT, ix[d]] = half_base / math.sqrt(2)
    Wk2[h + 2 * RECENCY_PAIR, ix["in_user"]] = half_rec / math.sqrt(2) / TURN_GAIN
    Wk2[h + SLOT, ix["in_user"]] = half_base / math.sqrt(2) / TURN_GAIN
    Wk2[h + 2 * RECENCY_PAIR, ix["role:user"]] = half_rec / math.sqrt(2)   # each user turn starts
    Wk2[h + SLOT, ix["role:user"]] = half_base / math.sqrt(2)              # fresh (value 0)
    if out_prefix == "user_noun":                    # what kind of thing the user's noun is
        for k, f in enumerate(SEM):
            Wv2[h + FP + 1 + k, ix[f"prop:{f}"]] = 1.0
            Wo2[ix[f"user_noun_prop:{f}"], h + FP + 1 + k] = USER_GAIN
        assert FP + 1 + len(SEM) < 64
    if out_prefix == "user_verb" and requests:   # "tell"/"show"... aren't the verb to echo
        Wk2[h + 2 * RECENCY_PAIR, ix["needs:request"]] = -4 * half_rec / math.sqrt(2)
        Wk2[h + SLOT, ix["needs:request"]] = -4 * half_base / math.sqrt(2)
    for n in range(FP):                              # carry the word's fingerprint
        Wv2[h + n, ix[f"fp:{n}"]] = 1.0
        Wo2[ix[f"{out_prefix}:{n}"], h + n] = USER_GAIN
    for d in kind_dims:                              # and whether it really is that kind
        Wv2[h + FP, ix[d]] = 1.0
    Wo2[ix[f"{out_prefix}_found"], h + FP] = USER_GAIN

user_word_head(0, VERBS, "user_verb")
user_word_head(64, NOUNS, "user_noun")

# Layer-2 feed-forward: 32 units per slot (one per fingerprint number), all sharing
# one gate. Verb slot: current word is I/we/you AND not in the user's turn AND a user
# verb was found. Noun slot: current word is a verb or "the/my/a" AND not in the
# user's turn AND a user noun was found. up = that fingerprint number.
SUBJECTS = ["class:PRON_I", "class:PRON_PL"]
OBJECT_LEADS = VERBS + [f"class:{c}" for c in ("DET", "DET_A", "DET_AN", "DET_PL")]
for slot, (leads, found, src) in enumerate(((SUBJECTS, "user_verb_found", "user_verb"),
                                            (OBJECT_LEADS, "user_noun_found", "user_noun"))):
    for n in range(FP):
        j = slot * FP + n
        for d in leads:
            Fg2[j, ix[d]] = FFN_GATE
        Fg2[j, ix[found]] = FFN_GATE / USER_GAIN
        Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
        Fg2[j, ix["CONST"]] = -1.5 * FFN_GATE
        if src == "user_noun":   # change 3: "what is your name?" -> don't parrot "name"
            Fg2[j, ix["last_wh"]] = -2 * FFN_GATE / QUESTION_GAIN
        Fu2[j, ix[f"{src}:{n}"]] = 1.0 / USER_GAIN
        Fd2[ix[f"cue:{n}"], j] = CUE_GAIN / (FFN_GATE / 2)
# One more unit with the verb-slot gate and up = 1: "we're in the user-verb slot".
j = 2 * FP
for d in SUBJECTS:
    Fg2[j, ix[d]] = FFN_GATE
Fg2[j, ix["user_verb_found"]] = FFN_GATE / USER_GAIN
Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
Fg2[j, ix["CONST"]] = -1.5 * FFN_GATE
Fu2[j, ix["CONST"]] = 1.0
Fd2[ix["verb_slot"], j] = CUE_GAIN / (FFN_GATE / 2)
# Change 1: object done. Current word is a noun AND the sentence already has its
# verb (head 2's verb_state = +1) AND we're not in the user's turn -> prefer ending.
j = 2 * FP + 1
for d in NOUNS:
    Fg2[j, ix[d]] = FFN_GATE
Fg2[j, ix["verb_state"]] = FFN_GATE / VERB_STATE_GAIN
Fg2[j, ix["question_state"]] = -2 * FFN_GATE / QUESTION_GAIN   # not inside a question
Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
Fg2[j, ix["CONST"]] = -1.5 * FFN_GATE
Fu2[j, ix["CONST"]] = 1.0
Fd2[ix["object_done"], j] = CUE_GAIN / (FFN_GATE / 2)

# Change 2: "Yes!" then "I". Layer-2 head 3 looks at the most recent word that
# isn't punctuation (so at "!" it sees "Yes") and reports whether it was an
# interjection. FFN: current is "." or "!" AND previous was an interjection AND
# not the user's turn -> prefer "I".
H2_3 = 128
PUNCT = ["class:PERIOD", "class:EXCL", "class:QMARK", "class:COMMA"]
Wq2[H2_3 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq2[H2_3 + SLOT, ix["CONST"]] = base
for d, sign in [("CONST", 1.0)] + [(d, -1.0) for d in PUNCT]:
    Wk2[H2_3 + 2 * RECENCY_PAIR, ix[d]] = sign * recency
    Wk2[H2_3 + SLOT, ix[d]] = sign * base
Wv2[H2_3, ix["class:INTERJ"]] = 1.0
Wv2[H2_3, ix["pair:no"]] = 1.0          # "no" is filed as a determiner first, but "No." is an answer
Wo2[ix["prev_interj"], H2_3] = CUE_GAIN
j = 2 * FP + 2
for d in ("class:PERIOD", "class:EXCL", "class:COMMA"):
    Fg2[j, ix[d]] = FFN_GATE
Fg2[j, ix["prev_interj"]] = FFN_GATE / CUE_GAIN
Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
Fg2[j, ix["CONST"]] = -1.5 * FFN_GATE
Fu2[j, ix["CONST"]] = 1.0
Fd2[ix["after_interj"], j] = CUE_GAIN / (FFN_GATE / 2)
# Change 3b: answering a what/who question, cancel head 9's "reuse the user's
# words" push (it made "What is your name?" -> "I am a name"). 32 units read
# head 9's memory and write its exact opposite into the cue channel.
for n in range(FP):
    j = 2 * FP + 3 + n
    Fg2[j, ix["last_wh"]] = FFN_GATE / QUESTION_GAIN
    Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
    Fg2[j, ix["CONST"]] = -0.5 * FFN_GATE
    Fu2[j, ix[f"convo:{n}"]] = 1.0
    Fd2[ix[f"uncopy:{n}"], j] = -(COPY_NATS / CUE_NATS) * (CUE_GAIN / MEMORY_GAIN) / (FFN_GATE / 2)
assert 3 * FP + 3 <= N_FF

# Fix: whole-sentence repeats. Layer-2 head 5 (rows 256..319) averages the
# fingerprints of every word said so far in the reply, ignoring position (the
# reply start is also a target, with no code, so it's never empty).
H2_5 = 256
Wq2[H2_5 + SLOT, ix["CONST"]] = ATTN_FOCUS
for d, wgt in (("CONST", 1.0), ("fp:-", -1.0), ("class:START", 1.0), ("in_user", -2.0 / TURN_GAIN)):
    Wk2[H2_5 + SLOT, ix[d]] = wgt * ATTN_FOCUS
for n in range(FP):
    Wv2[H2_5 + n, ix[f"fp:{n}"]] = 1.0
    Wo2[ix[f"said:{n}"], H2_5 + n] = MEMORY_GAIN

# Fix: "No! I like music." Layer-2 head 4 (rows 192..255): most recent of
# "no"/"nope" or a turn start; 1 if it was "no"/"nope". So after "No" the rest of
# the reply is in negative mode.
H2_4 = 192
NEG_WORDS = ["pair:no", "pair:nope"]
Wq2[H2_4 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq2[H2_4 + SLOT, ix["CONST"]] = base
for d in NEG_WORDS + ["class:START"]:
    Wk2[H2_4 + 2 * RECENCY_PAIR, ix[d]] = recency
    Wk2[H2_4 + SLOT, ix[d]] = base
for d in NEG_WORDS:
    Wv2[H2_4, ix[d]] = 1.0
Wo2[ix["neg_state"], H2_4] = CUE_GAIN

# In negative mode the verb cue moves from "I _" to "I do not _".
for j in list(range(FP)) + [2 * FP]:           # existing verb-cue units and verb-slot unit
    Fg2[j, ix["neg_state"]] = -2 * FFN_GATE / CUE_GAIN
j0 = 3 * FP + 3
def neg_gate(j, leads, need_found=True):
    for d in leads:
        Fg2[j, ix[d]] = FFN_GATE
    Fg2[j, ix["neg_state"]] = FFN_GATE / CUE_GAIN
    Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
    if need_found:
        Fg2[j, ix["user_verb_found"]] = FFN_GATE / USER_GAIN
    Fg2[j, ix["CONST"]] = (-2.5 if need_found else -1.5) * FFN_GATE
for n in range(FP):                            # "not" + user verb found -> cue that verb
    neg_gate(j0 + n, ["class:NOT"])
    Fu2[j0 + n, ix[f"user_verb:{n}"]] = 1.0 / USER_GAIN
    Fd2[ix[f"cue:{n}"], j0 + n] = CUE_GAIN / (FFN_GATE / 2)
neg_gate(j0 + FP, ["class:NOT"])               # ...and the other verbs step aside there
Fu2[j0 + FP, ix["CONST"]] = 1.0
Fd2[ix["verb_slot"], j0 + FP] = CUE_GAIN / (FFN_GATE / 2)
Fd2[ix["neg_adj"], j0 + FP] = CUE_GAIN / (FFN_GATE / 2)   # "I do not ___" wants a verb, not "happy"
neg_gate(j0 + FP + 1, SUBJECTS)                # "I" -> "do"
Fu2[j0 + FP + 1, ix["CONST"]] = 1.0
Fd2[ix["neg_do"], j0 + FP + 1] = CUE_GAIN / (FFN_GATE / 2)
neg_gate(j0 + FP + 2, ["class:DO_Q", "class:BE_AM"], need_found=False)   # "do"/"am" -> "not"
Fu2[j0 + FP + 2, ix["CONST"]] = 1.0                                        # ("I am not happy.")
Fd2[ix["neg_not"], j0 + FP + 2] = 2.5 * CUE_GAIN / (FFN_GATE / 2)   # must beat the copied "happy"
Fd2[ix["neg_adj"], j0 + FP + 2] = 1.5 * CUE_GAIN / (FFN_GATE / 2)   # ...which waits until after "not"
assert j0 + FP + 3 <= N_FF

# C/D: layer-2 head 6 (rows 320..383) finds the most recent "kind" word in the
# conversation (hi/how/thanks/bye/name/who), reset by the user's turn start.
H2_6 = 320
KIND_WORDS = {"k_greet": ["hi", "hello", "hey", "morning"], "k_how": ["how", "okay"],
              "k_thanks": ["thank", "thanks"], "k_bye": ["bye", "goodbye", "night"],
              "k_name": ["name"], "k_who": ["who"]}
Wq2[H2_6 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq2[H2_6 + SLOT, ix["CONST"]] = base
for d in [f"pair:{w}" for ws in KIND_WORDS.values() for w in ws] + ["role:user"]:
    Wk2[H2_6 + 2 * RECENCY_PAIR, ix[d]] = recency / 2     # half: it's a kind word (or turn start)
    Wk2[H2_6 + SLOT, ix[d]] = base / 2
Wk2[H2_6 + 2 * RECENCY_PAIR, ix["in_user"]] = recency / 2 / TURN_GAIN   # half: the user said it
Wk2[H2_6 + SLOT, ix["in_user"]] = base / 2 / TURN_GAIN
for slot, (kind, ws) in enumerate(KIND_WORDS.items()):
    for w in ws:
        Wv2[H2_6 + slot, ix[f"pair:{w}"]] = 1.0
    Wo2[ix[kind], H2_6 + slot] = CUE_GAIN

def reply_unit(j, leads, kinds, out, extra=(), threshold=1.5):
    """Layer-2 gate: one of `leads` AND one of `kinds` AND in the reply (+ extras)."""
    for d in leads:
        Fg2[j, ix[d]] = FFN_GATE
    for k in kinds:
        Fg2[j, ix[k]] = FFN_GATE / CUE_GAIN
    for d, wgt in extra:
        Fg2[j, ix[d]] = wgt * FFN_GATE
    Fg2[j, ix["in_user"]] = -2 * FFN_GATE / TURN_GAIN
    Fg2[j, ix["CONST"]] = -threshold * FFN_GATE
    Fu2[j, ix["CONST"]] = 1.0
    Fd2[ix[out], j] = CUE_GAIN / (FFN_GATE / 2)

START, ENDS2 = ["class:START"], ["class:PERIOD", "class:EXCL"]
LINKING = [f"class:{c}" for c in input_classes if c.startswith("VL_")]
no_verb = [("user_verb_found", -2 / USER_GAIN)]
k0 = j0 + FP + 3
for n, args in enumerate([
        (START, ["k_greet"], "greet_start"),
        (START, ["k_bye"], "bye_start"),
        (ENDS2 + ["class:COMMA"], ["k_bye"], "bye_end"),
        (START, ["k_thanks"], "thanks_start"),
        (["class:PRON_PL"], ["k_thanks"], "thanks_you"),
        (["class:BE_ARE"], ["k_thanks"], "thanks_are"),
        (START, ["k_how", "k_who"], "iam_start"),
        (["class:PRON_I"], ["k_how", "k_who", "k_greet"], "iam_I", no_verb),
        (["class:BE_AM"] + LINKING, ["k_how", "k_greet"], "feel_good"),
        (["class:BE_AM"], ["k_who"], "who_am"),
        (START, ["k_name"], "name_start")]):
    reply_unit(k0 + n, *args)
# D: what-question with no verb of its own ("What is your favorite food?"):
# "I" -> "like", unless it's about a name, "who", or "how".
reply_unit(k0 + 11, ["class:PRON_I"], [], "wh_like",
           extra=[("last_wh", 1 / QUESTION_GAIN)] + no_verb
                 + [(k, -2 / CUE_GAIN) for k in ("k_name", "k_who", "k_how")])
# Layer-2 head 7 (rows 384..447): most recent word that isn't an adjective or
# degree adverb; at an adjective that's the word before it ("is very happy" -> is).
H2_7 = 384
Wq2[H2_7 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq2[H2_7 + SLOT, ix["CONST"]] = base
for d, sign in (("CONST", 1.0), ("class:ADJ", -1.0), ("class:ADV_DEG", -1.0)):
    Wk2[H2_7 + 2 * RECENCY_PAIR, ix[d]] = sign * recency
    Wk2[H2_7 + SLOT, ix[d]] = sign * base
for c in input_classes:
    if c.startswith(("BE_", "VL_")):
        Wv2[H2_7, ix[f"class:{c}"]] = 1.0
Wo2[ix["after_be"], H2_7] = CUE_GAIN
# "Your weather is snowy." ends there instead of "is snowy cloud" (predicate adjective)
reply_unit(k0 + 13, ["class:ADJ"], ["after_be"], "adj_end")
# "How are you?" -> "I am good." ends there instead of "I am good work."
reply_unit(k0 + 12, ["class:ADJ"], ["k_how", "k_greet", "k_who", "k_thanks"], "adj_end")
# Layer-2 head 8 (rows 448..511): in the user's latest turn, did they say "my",
# a sad word, or a happy word? (most recent of these; each turn starts fresh)
H2_8 = 448
Wq2[H2_8 + 2 * RECENCY_PAIR + 1, ix["CONST"]] = recency
Wq2[H2_8 + SLOT, ix["CONST"]] = base
for d in ("pair:my", "val:sad", "val:glad", "role:user"):
    Wk2[H2_8 + 2 * RECENCY_PAIR, ix[d]] = recency / 2
    Wk2[H2_8 + SLOT, ix[d]] = base / 2
Wk2[H2_8 + 2 * RECENCY_PAIR, ix["in_user"]] = recency / 2 / TURN_GAIN
Wk2[H2_8 + SLOT, ix["in_user"]] = base / 2 / TURN_GAIN
for slot, (src_d, dst) in enumerate((("pair:my", "k_my"), ("val:sad", "k_sad"), ("val:glad", "k_glad"))):
    Wv2[H2_8 + slot, ix[src_d]] = 1.0
    Wo2[ix[dst], H2_8 + slot] = CUE_GAIN

ALL_KINDS = ["k_greet", "k_how", "k_thanks", "k_bye", "k_name", "k_who", "k_sad", "k_glad"]
statement = [("last_qmark", -2 / QUESTION_GAIN), ("user_noun_found", 1 / USER_GAIN)] \
            + [(k, -2 / CUE_GAIN) for k in ALL_KINDS]
more_units = [
    # 1: a reply sentence just ended (not right after "Yes!"/"Oh!") -> end the reply
    (ENDS2 + ["class:QMARK"], [], "reply_end", [("prev_interj", -2 / CUE_GAIN)], 0.5),
    # 2: statements: "My cat is sleeping." -> "Your cat is cute!"; else "The pizza is yummy!"
    (START, ["k_my"], "your_start", statement, 2.5),
    (START, [], "the_start", statement + [("k_my", -2 / CUE_GAIN)], 1.5),
    (["class:BE_IS", "class:BE_ARE"], [], "compliment", statement, 1.5),
    #    ...after "Your dog" (a noun, no verb yet) -> "is"
    (NOUNS, [], "stmt_is", statement + [("verb_state", -1 / VERB_STATE_GAIN)], 2.5),
    # "Bye" -> "Bye!" (then the reply ends) rather than "Bye, I ..."
    (["class:INTERJ"], ["k_bye"], "bye_punct", (), 1.5),
    # 2: feelings: "I am sad today." -> "I am sorry."; "I am so happy!" -> "Hooray! I am happy."
    (START, ["k_glad"], "hooray_start", (), 1.5),
    (["class:BE_AM"], ["k_sad"], "sorry_am", (), 1.5),
    (START, ["k_sad"], "iam_start", (), 1.5),
    (["class:PRON_I"], ["k_sad", "k_glad"], "iam_I", no_verb, 1.5),
    (["class:BE_AM"], ["k_glad"], "feel_good", (), 1.5),
    (["class:ADJ"], ["k_sad", "k_glad"], "adj_end", (), 1.5),
]
for n, (leads, kinds, out_d, extra, thr) in enumerate(more_units):
    reply_unit(k0 + 14 + n, leads, kinds, out_d, extra, thr)
assert k0 + 14 + len(more_units) <= N_FF, (k0 + 14 + len(more_units), N_FF)

tensors = {
    "token_embd.weight": E,
    "blk.0.attn_norm.weight": norm,
    "blk.0.attn_q.weight": Wq, "blk.0.attn_k.weight": Wk,
    "blk.0.attn_v.weight": Wv, "blk.0.attn_output.weight": Wo,
    "blk.0.ffn_norm.weight": norm.copy(),
    "blk.0.ffn_gate.weight": Fg,
    "blk.0.ffn_up.weight": Fu,
    "blk.0.ffn_down.weight": Fd,
    "blk.1.attn_norm.weight": norm.copy(),
    "blk.1.attn_q.weight": Wq2, "blk.1.attn_k.weight": Wk2,
    "blk.1.attn_v.weight": Wv2, "blk.1.attn_output.weight": Wo2,
    "blk.1.ffn_norm.weight": norm.copy(),
    "blk.1.ffn_gate.weight": Fg2,
    "blk.1.ffn_up.weight": Fu2,
    "blk.1.ffn_down.weight": Fd2,
    "output_norm.weight": norm.copy(),
    "output.weight": W * OUTPUT_SCALE,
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
w.add_block_count(2)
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
