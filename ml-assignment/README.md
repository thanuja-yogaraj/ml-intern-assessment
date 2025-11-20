# Trigram Language Model

This directory contains the core assignment files for the Trigram Language Model and Scaled Dot-Product Attention implementation.

## Installation

1. Install the required dependencies:
```bash
pip install -r ../requirements.txt
```

This will install:
- `pytest` for running tests
- `numpy` for numerical computations (Task 2)

## Task 1: Trigram Language Model

### Running the Model

#### Option 1: Using the Example Corpus
```bash
cd src
python generate.py
```

#### Option 2: Using Project Gutenberg Books
You can train the model on classic books from Project Gutenberg:

```bash
cd src
python generate.py alice        # Alice's Adventures in Wonderland
python generate.py pride        # Pride and Prejudice
python generate.py frankenstein # Frankenstein
python generate.py tale         # A Tale of Two Cities
```

The script will automatically download the text from Project Gutenberg, train the model, and generate new text.

### Running Tests

To run the unit tests:
```bash
pytest tests/test_ngram.py -v
```

### Project Structure

- `src/ngram_model.py`: Core TrigramModel class implementation
- `src/generate.py`: Script to train and generate text
- `src/utils.py`: Utility functions for text extraction and cleaning
- `tests/test_ngram.py`: Unit tests for the model
- `data/example_corpus.txt`: Example training corpus

## Task 2: Scaled Dot-Product Attention (Optional)

### Running the Demonstration

```bash
cd task2
python demo.py
```

This will run four demonstrations:
1. Basic scaled dot-product attention with batched inputs
2. Attention with masking (causal mask example)
3. Self-attention (Q = K = V)
4. Interpretable example showing attention aggregation

### Project Structure

- `task2/attention.py`: Core attention implementation using only numpy
- `task2/demo.py`: Demonstration script with multiple examples

### Usage Example

```python
import numpy as np
from attention import scaled_dot_product_attention

# Create sample Q, K, V matrices
Q = np.random.randn(2, 5, 8)  # (batch_size, seq_len_q, d_k)
K = np.random.randn(2, 6, 8)  # (batch_size, seq_len_k, d_k)
V = np.random.randn(2, 6, 10) # (batch_size, seq_len_k, d_v)

# Compute attention
output, attention_weights = scaled_dot_product_attention(Q, K, V)

print(f"Output shape: {output.shape}")  # (2, 5, 10)
print(f"Attention weights shape: {attention_weights.shape}")  # (2, 5, 6)
```

## Design Choices

Please see `evaluation.md` for a detailed 1-page summary of all design decisions and implementation choices for both tasks.
