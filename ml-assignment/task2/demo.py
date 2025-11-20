"""
Demonstration script for Scaled Dot-Product Attention.

This script shows how the attention mechanism works with sample Q, K, and V matrices.
"""

import numpy as np
from attention import scaled_dot_product_attention


def demo_basic_attention():
    """
    Basic demonstration of scaled dot-product attention.
    """
    print("=" * 70)
    print("Demo 1: Basic Scaled Dot-Product Attention")
    print("=" * 70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Define dimensions
    batch_size = 2
    seq_len_q = 3  # Query sequence length
    seq_len_k = 4  # Key/Value sequence length
    d_k = 8        # Dimension of queries and keys
    d_v = 6        # Dimension of values
    
    # Create sample Q, K, V matrices
    Q = np.random.randn(batch_size, seq_len_q, d_k)
    K = np.random.randn(batch_size, seq_len_k, d_k)
    V = np.random.randn(batch_size, seq_len_k, d_v)
    
    print(f"\nInput shapes:")
    print(f"Q (Queries): {Q.shape}")
    print(f"K (Keys):    {K.shape}")
    print(f"V (Values):  {V.shape}")
    
    # Compute attention
    output, attention_weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"\nOutput shapes:")
    print(f"Output:            {output.shape}")
    print(f"Attention weights: {attention_weights.shape}")
    
    print(f"\nAttention weights for first batch (showing which keys each query attends to):")
    print(attention_weights[0])
    print(f"\nSum of attention weights per query (should be 1.0):")
    print(attention_weights[0].sum(axis=-1))
    
    print(f"\nSample output values (first batch, first query):")
    print(output[0, 0, :])


def demo_attention_with_mask():
    """
    Demonstration of attention with masking.
    """
    print("\n" + "=" * 70)
    print("Demo 2: Attention with Masking")
    print("=" * 70)
    
    np.random.seed(42)
    
    seq_len = 5
    d_k = 4
    d_v = 4
    
    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)
    V = np.random.randn(seq_len, d_v)
    
    # Create a causal mask (lower triangular matrix)
    # This is commonly used in autoregressive models like GPT
    # to prevent attending to future positions
    mask = np.tril(np.ones((seq_len, seq_len)))
    
    print(f"\nMask shape: {mask.shape}")
    print(f"Mask (1 = attend, 0 = mask):")
    print(mask.astype(int))
    
    output, attention_weights = scaled_dot_product_attention(Q, K, V, mask=mask)
    
    print(f"\nAttention weights with mask:")
    print(attention_weights)
    print(f"\nNote: Masked positions have attention weight 0")


def demo_self_attention():
    """
    Demonstration of self-attention (Q = K = V).
    """
    print("\n" + "=" * 70)
    print("Demo 3: Self-Attention (Q = K = V)")
    print("=" * 70)
    
    np.random.seed(42)
    
    seq_len = 4
    d_model = 6
    
    # In self-attention, Q, K, and V are all the same
    X = np.random.randn(seq_len, d_model)
    Q = K = V = X
    
    print(f"\nInput sequence shape: {X.shape}")
    print(f"Input sequence:")
    print(X)
    
    output, attention_weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"\nAttention weights (how each position attends to others):")
    print(attention_weights)
    
    print(f"\nOutput (attended representation):")
    print(output)


def demo_single_head_attention():
    """
    Demonstration showing how attention aggregates information.
    """
    print("\n" + "=" * 70)
    print("Demo 4: Understanding Attention Aggregation")
    print("=" * 70)
    
    # Create a simple example where we can see what attention does
    seq_len = 3
    d_k = 2
    d_v = 2
    
    # Simple queries, keys, and values
    Q = np.array([[1.0, 0.0],   # Query 1: interested in first dimension
                  [0.0, 1.0],   # Query 2: interested in second dimension
                  [1.0, 1.0]])  # Query 3: interested in both
    
    K = np.array([[1.0, 0.0],   # Key 1: strong in first dimension
                  [0.0, 1.0],   # Key 2: strong in second dimension
                  [0.5, 0.5]])  # Key 3: balanced
    
    V = np.array([[10.0, 0.0],  # Value 1: high value in first dimension
                  [0.0, 10.0],  # Value 2: high value in second dimension
                  [5.0, 5.0]])  # Value 3: balanced value
    
    print(f"\nQueries (what we're looking for):")
    print(Q)
    print(f"\nKeys (what information is available):")
    print(K)
    print(f"\nValues (the actual information):")
    print(V)
    
    output, attention_weights = scaled_dot_product_attention(Q, K, V)
    
    print(f"\nAttention weights:")
    print(attention_weights)
    print(f"\nOutput (weighted combination of values):")
    print(output)
    print(f"\nInterpretation:")
    print(f"- Query 1 matches Key 1 best, so it gets mostly Value 1")
    print(f"- Query 2 matches Key 2 best, so it gets mostly Value 2")
    print(f"- Query 3 matches all keys, so it gets a blend of all values")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Scaled Dot-Product Attention Demonstration")
    print("=" * 70)
    
    # Run all demos
    demo_basic_attention()
    demo_attention_with_mask()
    demo_self_attention()
    demo_single_head_attention()
    
    print("\n" + "=" * 70)
    print("Demonstration Complete!")
    print("=" * 70)

