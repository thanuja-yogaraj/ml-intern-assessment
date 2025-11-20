# Evaluation

## Design Choices Summary

### Task 1: Trigram Language Model

#### 1. N-gram Count Storage
I chose to use **nested dictionaries** (`defaultdict(lambda: defaultdict(lambda: defaultdict(int)))`) to store trigram counts. This structure allows efficient access as `counts[w1][w2][w3] = count`. The nested defaultdict approach automatically creates missing keys, simplifying the counting logic and avoiding KeyError exceptions. This is memory-efficient for sparse n-gram distributions and provides O(1) average-case lookup time.

#### 2. Text Cleaning and Preprocessing
- **Lowercasing**: All text is converted to lowercase to ensure consistent tokenization and reduce vocabulary size.
- **Punctuation Handling**: Punctuation is removed while preserving sentence boundaries. Sentence-ending punctuation (`.`, `!`, `?`) is replaced with whitespace to maintain natural sentence flow.
- **Whitespace Normalization**: Multiple whitespace characters are collapsed to single spaces.
- **Tokenization**: Simple whitespace-based tokenization is used, splitting on spaces.

#### 3. Padding Strategy
The model uses **two start tokens** (`<START>`) at the beginning of sequences to provide sufficient context for the first generated word. This is necessary because trigrams require two words of context. A single `<END>` token marks sentence boundaries. During training, each sentence is padded as: `[<START>, <START>, ...tokens..., <END>]`.

#### 4. Unknown Word Handling
During training, all words are added to a vocabulary set. While the current implementation doesn't explicitly replace unknown words during training (since we train on the full corpus), the architecture supports this. Unknown words could be replaced with `<UNK>` token if needed for handling out-of-vocabulary words during inference.

#### 5. Probabilistic Generation
The `generate` function implements **weighted random sampling**:
- For each position, it computes the probability distribution over possible next words given the current two-word context.
- Probabilities are calculated by normalizing counts: `P(w3|w1,w2) = count(w1,w2,w3) / sum(count(w1,w2,*))`.
- `random.choices()` with weights is used for probabilistic sampling (not just argmax), ensuring diverse and natural text generation.
- Generation continues until `<END>` token is sampled or `max_length` is reached.

#### 6. Data Extraction
Utility functions are provided to download and clean text from Project Gutenberg. The extraction function removes Gutenberg metadata headers and footers, preserving only the main text content. Support is included for popular books: Alice in Wonderland, Pride and Prejudice, Frankenstein, and A Tale of Two Cities.

---

### Task 2: Scaled Dot-Product Attention

#### 1. Implementation Details
The attention mechanism follows the formula from "Attention Is All You Need":
```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

#### 2. Numerical Stability
- **Softmax Implementation**: Uses the numerically stable version: `softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))`. Subtracting the maximum prevents overflow when computing exponentials.
- **Scaling Factor**: The `1/√d_k` scaling prevents dot products from growing too large, which would saturate the softmax and cause vanishing gradients.

#### 3. Masking Support
The implementation supports optional masking for:
- **Causal masking**: Prevents attending to future positions (used in autoregressive models).
- **Padding masking**: Masks out padding tokens.
- Masks are applied by adding `-inf` to masked positions before softmax, ensuring they receive zero attention weight.

#### 4. Broadcasting Support
The implementation supports batched inputs with arbitrary leading dimensions, making it compatible with various batch shapes: `(batch_size, seq_len, d_k)` or `(batch_size, num_heads, seq_len, d_k)` for multi-head attention.

#### 5. Demonstration
The demo script includes four scenarios:
1. **Basic attention**: Shows standard attention computation with batched inputs.
2. **Masked attention**: Demonstrates causal masking for autoregressive models.
3. **Self-attention**: Shows the case where Q=K=V (common in Transformers).
4. **Interpretable example**: Uses simple vectors to illustrate how attention aggregates information.

---

## Testing Steps

### Task 1 Testing:
1. Run unit tests: `pytest tests/test_ngram.py -v`
2. Generate text with example corpus: `python src/generate.py`
3. Generate text with Project Gutenberg: `python src/generate.py alice`

### Task 2 Testing:
1. Run demonstration: `python task2/demo.py`
2. The demo shows attention with various configurations and validates the implementation.

---

## Key Design Principles

1. **Simplicity**: Clean, readable code with clear separation of concerns.
2. **Efficiency**: Data structures chosen for optimal performance (O(1) lookups, memory-efficient storage).
3. **Robustness**: Handles edge cases (empty text, short sequences, missing contexts).
4. **Extensibility**: Architecture supports future enhancements (unknown word handling, smoothing, etc.).
