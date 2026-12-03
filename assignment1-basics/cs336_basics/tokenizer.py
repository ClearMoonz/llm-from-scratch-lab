"""Byte-level BPE with incremental training counts and bounded encoding cache."""

import base64
import heapq
import itertools
import json
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterable, Iterator

import regex

PAT = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
PRETOKEN = regex.compile(PAT)


def _special_pattern(special_tokens):
    if any(not token for token in special_tokens):
        raise ValueError("Special tokens cannot be empty")
    tokens = sorted(set(special_tokens), key=lambda token: (-len(token), token))
    return regex.compile("|".join(regex.escape(token) for token in tokens)) if tokens else None


def _pieces(text, special_pattern):
    """Yield (text, is_special, start_offset) without materializing all matches."""
    start = 0
    if special_pattern:
        for special in special_pattern.finditer(text):
            for match in PRETOKEN.finditer(text, start, special.start()):
                yield match.group(), False, match.start()
            yield special.group(), True, special.start()
            start = special.end()
    for match in PRETOKEN.finditer(text, start):
        yield match.group(), False, match.start()


def _merge(tokens, pair):
    merged = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            merged.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def _stream_cutoff(text, specials, pattern):
    trailing = deque(_pieces(text, pattern), maxlen=3)
    cutoff = trailing[0][2] if len(trailing) == 3 else 0
    for special in specials:
        for length in range(1, min(len(special), len(text) + 1)):
            if text.endswith(special[:length]):
                cutoff = min(cutoff, len(text) - length)
    # A long partial special token may begin inside a regular pre-token.
    # Retain that whole pre-token until it is clear whether the special matches.
    if cutoff:
        for word, _, start in _pieces(text, pattern):
            if start <= cutoff < start + len(word):
                return start
    return cutoff


class _ReversePair:
    # Python's min heap must prefer the greatest byte pair on a frequency tie.
    __slots__ = ("pair",)

    def __init__(self, pair):
        self.pair = pair

    def __lt__(self, other):
        return self.pair > other.pair

    def __eq__(self, other):
        return self.pair == other.pair


def train_bpe(input_path, vocab_size, special_tokens, **kwargs):
    specials = list(dict.fromkeys(special_tokens))
    if vocab_size < 256 + len(specials):
        raise ValueError("Vocabulary must fit the 256 bytes and special tokens")
    special_pattern = _special_pattern(specials)
    vocab = {i: bytes([i]) for i in range(256)}
    for token in specials:
        vocab[len(vocab)] = token.encode("utf-8")
    # Read document segments, rather than splitting at lines: merges involving
    # whitespace must remain identical to pre-tokenizing the full document.
    word_counts = Counter()
    pending = ""
    with open(input_path, encoding="utf-8") as stream:
        while chunk := stream.read(1 << 20):
            pending += chunk
            if special_pattern:
                boundaries = list(special_pattern.finditer(pending))
                end = boundaries[-1].end() if boundaries else _stream_cutoff(pending, specials, special_pattern)
            else:
                # Retain the trailing pre-token, whose match may extend.
                trailing = deque(PRETOKEN.finditer(pending), maxlen=3)
                end = trailing[0].start() if len(trailing) == 3 else 0
            for word, special, start in _pieces(pending, special_pattern):
                if start >= end:
                    break
                if not special:
                    word_counts[word.encode("utf-8")] += 1
            pending = pending[end:]
    for word, special, _ in _pieces(pending, special_pattern):
        if not special:
            word_counts[word.encode("utf-8")] += 1

    words = [[bytes([byte]) for byte in word] for word in word_counts]
    frequencies = list(word_counts.values())
    counts = Counter()
    occurrences = defaultdict(set)
    for word_id, tokens in enumerate(words):
        for pair, count in Counter(itertools.pairwise(tokens)).items():
            counts[pair] += frequencies[word_id] * count
            occurrences[pair].add(word_id)
    heap = [(-count, _ReversePair(pair)) for pair, count in counts.items()]
    heapq.heapify(heap)
    merges = []
    while len(vocab) < vocab_size and heap:
        negative_count, item = heapq.heappop(heap)
        pair = item.pair
        if counts.get(pair, 0) != -negative_count or negative_count == 0:
            continue
        merges.append(pair)
        vocab[len(vocab)] = pair[0] + pair[1]
        changed = set()
        for word_id in tuple(occurrences[pair]):
            before = words[word_id]
            old_pairs = Counter(itertools.pairwise(before))
            after = _merge(before, pair)
            words[word_id] = after
            new_pairs = Counter(itertools.pairwise(after))
            for changed_pair in old_pairs.keys() | new_pairs.keys():
                delta = new_pairs[changed_pair] - old_pairs[changed_pair]
                if delta:
                    counts[changed_pair] += delta * frequencies[word_id]
                    changed.add(changed_pair)
                if changed_pair not in new_pairs:
                    occurrences[changed_pair].discard(word_id)
                elif changed_pair not in old_pairs:
                    occurrences[changed_pair].add(word_id)
        for changed_pair in changed:
            if counts[changed_pair] > 0:
                heapq.heappush(heap, (-counts[changed_pair], _ReversePair(changed_pair)))
        # Bound stale heap entries during long vocabulary training runs.
        if len(heap) > 4 * len(counts) + 1000:
            heap = [(-count, _ReversePair(p)) for p, count in counts.items() if count > 0]
            heapq.heapify(heap)
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(dict.fromkeys(special_tokens or []))
        self.special_pattern = _special_pattern(self.special_tokens)
        self.byte_to_id = {token: index for index, token in self.vocab.items()}
        for special in self.special_tokens:
            token = special.encode("utf-8")
            if token not in self.byte_to_id:
                index = max(self.vocab, default=-1) + 1
                self.vocab[index] = token
                self.byte_to_id[token] = index
        if any(bytes([byte]) not in self.byte_to_id for byte in range(256)):
            raise ValueError("A byte-level tokenizer must contain all 256 bytes")
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.cache = OrderedDict()

    def _encode_word(self, word):
        if word in self.cache:
            self.cache.move_to_end(word)
            return self.cache[word]
        tokens = [bytes([byte]) for byte in word.encode("utf-8")]
        while len(tokens) > 1:
            pair = min(itertools.pairwise(tokens), key=lambda p: self.merge_ranks.get(p, float("inf")))
            if pair not in self.merge_ranks:
                break
            tokens = _merge(tokens, pair)
        ids = tuple(self.byte_to_id[token] for token in tokens)
        if len(word) <= 128:
            self.cache[word] = ids
            if len(self.cache) > 8192:
                self.cache.popitem(last=False)
        return ids

    def _iter_encode(self, text, stop=None):
        for word, special, start in _pieces(text, self.special_pattern):
            if stop is not None and start >= stop:
                break
            if special:
                yield self.byte_to_id[word.encode("utf-8")]
            else:
                yield from self._encode_word(word)

    def encode(self, text: str) -> list[int]:
        return list(self._iter_encode(text))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pending = ""
        for chunk in iterable:
            pending += chunk
            cutoff = _stream_cutoff(pending, self.special_tokens, self.special_pattern)
            if cutoff:
                # Match against the full buffer: truncating before matching
                # changes the whitespace regex's end-of-string lookahead.
                yield from self._iter_encode(pending, stop=cutoff)
                pending = pending[cutoff:]
        yield from self._iter_encode(pending)

    def decode(self, ids) -> str:
        return b"".join(self.vocab[index] for index in ids).decode("utf-8", errors="replace")

    def save(self, vocab_filepath, merges_filepath):
        with open(vocab_filepath, "w", encoding="utf-8") as stream:
            json.dump({str(i): base64.b64encode(token).decode("ascii") for i, token in self.vocab.items()}, stream)
        with open(merges_filepath, "w", encoding="utf-8") as stream:
            json.dump(
                [[base64.b64encode(a).decode("ascii"), base64.b64encode(b).decode("ascii")] for a, b in self.merges],
                stream,
            )

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, encoding="utf-8") as stream:
            vocab = {int(i): base64.b64decode(token) for i, token in json.load(stream).items()}
        with open(merges_filepath, encoding="utf-8") as stream:
            merges = [tuple(base64.b64decode(token) for token in pair) for pair in json.load(stream)]
        return cls(vocab, merges, special_tokens)
