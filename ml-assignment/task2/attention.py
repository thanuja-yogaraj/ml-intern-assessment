"""
Implementation of Scaled Dot-Product Attention from "Attention Is All You Need".

This module implements the core attention mechanism used in Transformer architectures.
"""

import numpy as np


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Computes scaled dot-product attention as described in "Attention Is All You Need".
    
    Formula: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    
    Args:
        Q (numpy.ndarray): Query matrix of shape (..., seq_len_q, d_k)
        K (numpy.ndarray): Key matrix of shape (..., seq_len_k, d_k)
        V (numpy.ndarray): Value matrix of shape (..., seq_len_k, d_v)
        mask (numpy.ndarray, optional): Mask to apply to attention scores.
                                       Shape should be broadcastable to (..., seq_len_q, seq_len_k).
                                       Typically contains 0s for positions to mask and 1s for valid positions.
                                       If None, no masking is applied.
    
    Returns:
        tuple: A tuple containing:
            - output (numpy.ndarray): The attended output of shape (..., seq_len_q, d_v)
            - attention_weights (numpy.ndarray): The attention weights (softmax output) 
                                                of shape (..., seq_len_q, seq_len_k)
    
    Raises:
        ValueError: If input dimensions are incompatible.
    """
    # Validate input shapes
    if Q.shape[-1] != K.shape[-1]:
        raise ValueError(f"Q and K must have the same last dimension. Got Q: {Q.shape}, K: {K.shape}")
    
    if K.shape[-2] != V.shape[-2]:
        raise ValueError(f"K and V must have the same second-to-last dimension. Got K: {K.shape}, V: {V.shape}")
    
    # Get the dimension of the keys (d_k)
    d_k = Q.shape[-1]
    
    # Step 1: Compute QK^T (dot product of queries and keys)
    # Q: (..., seq_len_q, d_k), K: (..., seq_len_k, d_k)
    # QK^T: (..., seq_len_q, seq_len_k)
    # Transpose last two dimensions of K: (..., d_k, seq_len_k)
    K_transposed = np.swapaxes(K, -2, -1)  # Swap last two dimensions
    scores = np.matmul(Q, K_transposed)
    
    # Step 2: Scale by sqrt(d_k) to prevent large dot products from saturating softmax
    # This scaling helps with gradient flow during training
    scaled_scores = scores / np.sqrt(d_k)
    
    # Step 3: Apply mask if provided
    # Mask values: 1 or True = keep, 0 or False = mask out
    # We convert to: keep = 0 (no change), mask = -inf (will become 0 after softmax)
    if mask is not None:
        # Convert mask to float if needed
        mask = mask.astype(float)
        
        # If mask contains 0s and 1s (or True/False), convert 0s to -inf for masking
        # 1/True -> 0 (no change), 0/False -> -inf (mask out)
        mask = np.where(mask == 0, -np.inf, 0.0)
        
        # Add mask to scaled scores (masked positions will become -inf)
        scaled_scores = scaled_scores + mask
    
    # Step 4: Apply softmax to get attention weights
    # Softmax is applied along the last dimension (over keys)
    # This gives the probability distribution over keys for each query
    attention_weights = softmax(scaled_scores, axis=-1)
    
    # Step 5: Multiply attention weights by values to get the final output
    # attention_weights: (..., seq_len_q, seq_len_k)
    # V: (..., seq_len_k, d_v)
    # output: (..., seq_len_q, d_v)
    output = np.matmul(attention_weights, V)
    
    return output, attention_weights


def softmax(x, axis=-1):
    """
    Computes the softmax function along the specified axis.
    
    Uses the numerically stable version: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    
    Args:
        x (numpy.ndarray): Input array
        axis (int): Axis along which to compute softmax
    
    Returns:
        numpy.ndarray: Softmax output with the same shape as input
    """
    # Subtract the maximum for numerical stability
    # This prevents overflow when computing exp(x)
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    
    # Compute exp
    exp_x = np.exp(x_shifted)
    
    # Normalize by sum
    softmax_output = exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    return softmax_output

