# Assignment Verification Checklist

## Task 1: Trigram Language Model Requirements

### Core Requirements
- [x] **Trigram (N=3) model from scratch** - ✅ Implemented in `ml-assignment/src/ngram_model.py`
- [x] **Text cleaning** - ✅ Implemented in `_clean_text()` method (lowercase, punctuation removal)
- [x] **Padding** - ✅ Two `<START>` tokens and `<END>` token implemented
- [x] **Unknown words handling** - ✅ Vocabulary tracking with `<UNK>` token support
- [x] **Generate function** - ✅ Implemented with probabilistic sampling (not argmax)
- [x] **Well-documented code** - ✅ All methods have docstrings and comments
- [x] **1-page summary in evaluation.md** - ✅ Complete design choices documented
- [x] **Data extraction code** - ✅ Implemented in `ml-assignment/src/utils.py` with Project Gutenberg support

### Implementation Details
- [x] **Nested dictionary storage** - ✅ `defaultdict(lambda: defaultdict(lambda: defaultdict(int)))`
- [x] **Probabilistic sampling** - ✅ Uses `random.choices()` with weights, not just argmax
- [x] **Counts to probabilities** - ✅ `_get_next_word_probabilities()` converts counts to probabilities
- [x] **Project Gutenberg support** - ✅ Supports all 4 recommended books (Alice, Pride, Frankenstein, Tale)

### Testing
- [x] **All tests pass** - ✅ `pytest tests/test_ngram.py` - 3/3 tests passing
- [x] **Generate script works** - ✅ `python src/generate.py` runs successfully

## Task 2: Scaled Dot-Product Attention Requirements

### Core Requirements
- [x] **Function name** - ✅ `scaled_dot_product_attention(Q, K, V, mask=None)`
- [x] **Only numpy** - ✅ Only uses `import numpy as np`, no other ML libraries
- [x] **Input: Q, K, V numpy arrays** - ✅ Accepts numpy arrays with proper shape validation
- [x] **Optional mask parameter** - ✅ Supports masking with proper handling
- [x] **Output: attended output + attention weights** - ✅ Returns tuple of (output, attention_weights)
- [x] **Well-documented** - ✅ Extensive comments explaining each step
- [x] **Demonstration script** - ✅ `task2/demo.py` with 4 comprehensive demos
- [x] **Explanation in evaluation.md** - ✅ Task 2 section added to evaluation.md
- [x] **New directory for Task 2** - ✅ Created `ml-assignment/task2/` directory

### Implementation Details
- [x] **Correct formula** - ✅ `softmax(QK^T / sqrt(d_k)) * V`
- [x] **Numerically stable softmax** - ✅ Subtracts max before exp
- [x] **Scaling by sqrt(d_k)** - ✅ Properly implemented
- [x] **Mask handling** - ✅ Converts mask to -inf for masked positions

## General Requirements

### Documentation
- [x] **README.md with running instructions** - ✅ Complete instructions in `ml-assignment/README.md`
- [x] **evaluation.md with design choices** - ✅ 1-page summary for both tasks
- [x] **requirements.txt updated** - ✅ Includes pytest and numpy

### Code Quality
- [x] **No linter errors** - ✅ All files pass linting
- [x] **Clean code structure** - ✅ Well-organized with proper separation of concerns
- [x] **Error handling** - ✅ Handles edge cases (empty text, missing contexts)

