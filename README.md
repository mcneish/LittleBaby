# LittleBaby

A tiny language model that was never trained on anything.

Instead of learning from data, every weight was worked out by hand (that is, the hand of my good friend Claude). `littlebaby_english.txt` is a list of about 900 words, some grammar rules (what kind of word can follow what), a few common word pairs, and some topics. `build_word_llm.py` turns that into numbers and writes a normal GGUF file.

It runs in your favorite program built on llama.cpp. It mostly says cute nonsense like "I could eat rice. I was smelling delicious!" but it does try to stay on topic.

* v1.0 (383K params): one attention head that keeps track of the topic
* v2.0 (623K params): adds a second head that notices when a sentence already has a verb, so it stops rambling
* v2.1 (624K params): it now knows its name is LittleBaby
* v3.0 (624K params): adds a third head that remembers who the sentence is about, so "the cats always" is followed by "like" and not "likes", maintaining number agreement
* v4.0 (624K params): verbs now know what kind of word fits after them, so you eat food and listen to music
* v5.0 (6.9M params): twice the words, a second layer, answers yes/no questions, ends questions with "?", reuses your words in its reply ("Do you like music?" -> "I like music."), and knows you drink drinks and ride vehicles
* v6.0 (7.1M params): handles everyday chat ("Hi!" -> "Hi. I am good.", "Thank you!" -> "You are welcome!", "Who are you?" -> "I am LittleBaby."), reacts to what you tell it ("I am sad today." -> "I am sorry.", "My cat is sleeping." -> "Your cat is cute."), says "No. I do not like music." instead of "No, I like music.", knows who can do what (cats purr, rain falls) and what adjectives fit, stops after one good sentence, and stops repeating itself


To rebuild:

```
pip install numpy gguf
python build_word_llm.py
```


Edit `littlebaby_english.txt` if you want to teach it new words.
