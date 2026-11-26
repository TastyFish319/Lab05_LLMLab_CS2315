import os
import regex as re

from collections import Counter, defaultdict

Pair = tuple[bytes, bytes]
Word = tuple[bytes, ...]

PREPAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PREPAT_compile = re.compile(PREPAT)

def split_special(
        text: str,
        special_tokens: list[str]
) -> list[str]:
    if not special_tokens:
        return [text]

    PAT = "|".join(re.escape(token) for token in special_tokens)
    splited = re.split(PAT, text)
    return splited

def pretokenize(text: str) -> Counter[str]:
    counter = Counter()
    for item in PREPAT_compile.finditer(text):
        pretoken = item.group()
        counter[pretoken] += 1
    return counter

def get_pairs(word: Word) -> Counter[Pair]:
    return Counter(zip(word, word[1:]))

def merge_word(
        word: Word, 
        best_pair: Pair, 
) -> Word:
    merged = best_pair[0] + best_pair[1]
    new_word = []
    i = 0

    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == best_pair:
            new_word.append(merged)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)



def train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Main function for training bpe, also the api.
    """
    # Pretokenization stage
    total_count = Counter()
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    for chunks in split_special(text, special_tokens):
        total_count.update(pretokenize(chunks))

    # Initialization stage
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({i + 256: special_tokens[i].encode("utf-8") for i in range(len(special_tokens))})
    merges: list[tuple[bytes, bytes]] = []

    # Transfer strings in total_count into byte strings
    # Using lists to store, instead of Counters
    # Easier to update, and assigns a unique id to each word(the index)
    words: list[Word] = []
    weights: list[int] = []
    for key, freq in total_count.items():
        words.append(tuple(bytes([b]) for b in key.encode("utf-8")))
        weights.append(freq)

    # Count adjacent byte pairs
    # Mapping each byte pair to the words that contains it
    pair_count: Counter[Pair] = Counter()
    pair_to_words: dict[Pair, set[int]] = defaultdict(set)
    for word_id, (word, weight) in enumerate(zip(words, weights)):
        for pair, times in get_pairs(word).items():
            pair_count[pair] += times * weight
            pair_to_words[pair].add(word_id)

    # Main merging iteration
    while len(vocab) < vocab_size and pair_count:
        best_pair, best_freq = max(
            pair_count.items(),
            key=lambda item: (item[1], item[0])
        )

        # Indentify the affected words
        affected_word_ids = tuple(pair_to_words[best_pair])
        for word_id in affected_word_ids:
            old_word = words[word_id]
            weight = weights[word_id]

            # Remove the affect of the pairs in the old word
            for old_pair, times in get_pairs(old_word).items():
                pair_count[old_pair] -= weight * times
                if pair_count[old_pair] == 0:
                    del pair_count[old_pair]

                # Remove the old word from the pair-word map
                word_ids = pair_to_words[old_pair]
                word_ids.remove(word_id)
                if not word_ids:
                    del pair_to_words[old_pair]

            # Merge the old word and calculate the contributions of the new word
            new_word = merge_word(old_word, best_pair)
            words[word_id] = new_word
            for new_pair, times in get_pairs(new_word).items():
                pair_count[new_pair] += times * weight
                pair_to_words[new_pair].add(word_id)

        merges.append(best_pair)
        vocab[len(vocab)] = best_pair[0] + best_pair[1]

    return vocab, merges