# Author: Mingze Li

# import sys
import csv
# import random
import pickle
import re
import string

# import pandas as pd
# import torch
# import torch.nn as nn
# import numpy as np

def tokenize(vocab: dict[str, list], org: str, which: int): # tokenize a word into integer using vocab,
    if (org not in vocab): # add new word if not present
        vocab[org] = [vocab["<COUNTS>"][0], -1, -1]
        vocab["<COUNTS>"][0] += 1
    if (vocab[org][which] == -1): # add language specific token for which
        vocab[org][which] = vocab["<COUNTS>"][which]
        vocab["<COUNTS>"][which] += 1
    return vocab[org] # return id of word

def vocab_and_tokenize_words(data: csv.DictReader):
    vocab = {"<COUNTS>": [2, 2, 2], "<SOS>": [0, 0, 0], "<EOS>": [1, 1, 1]} # vocab dictionary
    pairs = [] # sentence pairs in tokenized form
    row_num = 1
    for row in data:
        row_num += 1
        eng_texts = row["translation"].strip().lower()
        old_texts = row["original"].strip().lower()
        # use https://pythex.org/ to text regex
        # split paragraphs of text into sentences
        eng_sentences = list(filter(None,re.split(r'([.!?\;\:])+|-\s+', eng_texts))) 
        old_sentences = list(filter(None,re.split(r'([.!?\;\:])+|-\s+', old_texts)))
        if (len(eng_sentences) == len(old_sentences)): # throw out cases where sentence count don't match
            for i in range(len(eng_sentences)): # tokenize per sentence
                eng_text = eng_sentences[i].split()
                eng_text[:] = [x if x != "&" else "and" for x in eng_text] # replace instances of & with and
                old_text = old_sentences[i].split()
                eng_words = [word.strip(string.punctuation) for word in eng_text]
                eng_words = [word for word in eng_words if word] # prevent empty spaces
                old_words = [word.strip(string.punctuation) for word in old_text]
                old_words = [word for word in old_words if word] # prevent empty spaces
                eng_tokens = [0]
                for w in eng_words:
                    eng_tokens.append(tokenize(vocab, w, 1))
                eng_tokens.append(1)
                old_tokens = [0]
                for w in old_words:
                    old_tokens.append(tokenize(vocab, w, 2))
                old_tokens.append(1)
                if (len(eng_tokens) < 3 or len(old_tokens) < 3):
                    continue
                pairs.append([eng_tokens, old_tokens])
        else:
            print(str(row_num) + " " + str(len(eng_sentences)) + " " + str(len(old_sentences)))
    print(len(pairs))
    return vocab, pairs

def vocab_and_tokenize_chars(data: csv.DictReader):
    vocab = {"<COUNTS>": [2, 2, 2], "<SOS>": [0, 0, 0], "<EOS>": [1, 1, 1]} # vocab dictionary
    pairs = [] # paragraph pairs in tokenized form
    for row in data:
        eng_text = row["translation"]
        old_text = row["original"]
        eng_tokens = [0]
        for c in eng_text:
            eng_tokens.append(tokenize(vocab, c, 1))
        eng_tokens.append(1)
        old_tokens = [0]
        for c in old_text:
            old_tokens.append(tokenize(vocab, c, 2))
        old_tokens.append(1)
        pairs.append([eng_tokens, old_tokens])
    return vocab, pairs

if __name__ == "__main__":
    data = csv.DictReader(open("the_old_english_dataset.csv"))
    # data = pd.read_csv("hf://datasets/apssg96/the-old-english-dataset/the_old_english_dataset.csv")
    X, P = vocab_and_tokenize_words(data)
    with open('vocab_and_pairs.pkl', 'wb') as f:
        pickle.dump((X, P), f)