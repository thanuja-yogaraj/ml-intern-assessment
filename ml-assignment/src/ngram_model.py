import random
import re
from collections import defaultdict

class TrigramModel:
    def __init__(self):
        """
        Initializes the TrigramModel.
        Uses nested dictionaries to store trigram counts: counts[w1][w2][w3] = count
        """
        # Nested dictionary to store trigram counts: counts[w1][w2][w3] = count
        self.counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        
        # Set to track all words seen during training (for unknown word handling)
        self.vocabulary = set()
        
        # Special tokens
        self.START_TOKEN = "<START>"
        self.END_TOKEN = "<END>"
        self.UNK_TOKEN = "<UNK>"
        
        # Flag to check if model has been trained
        self.trained = False

    def _clean_text(self, text):
        """
        Cleans the text by converting to lowercase and removing punctuation.
        
        Args:
            text (str): Raw text input
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove all punctuation (including sentence-ending punctuation)
        # This simplifies the model - sentence boundaries are naturally handled
        # by the context window and end tokens
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()

    def _tokenize(self, text):
        """
        Tokenizes the cleaned text into words.
        
        Args:
            text (str): Cleaned text
            
        Returns:
            list: List of tokens (words)
        """
        if not text:
            return []
        return text.split()

    def fit(self, text):
        """
        Trains the trigram model on the given text.

        Args:
            text (str): The text to train the model on.
        """
        if not text or not text.strip():
            self.trained = True
            return
        
        # Clean the text
        cleaned_text = self._clean_text(text)
        
        # Tokenize into words
        tokens = self._tokenize(cleaned_text)
        
        if not tokens:
            self.trained = True
            return
        
        # Build vocabulary from training data
        self.vocabulary = set(tokens)
        
        # Pad with start tokens (need 2 start tokens for trigram context)
        # and end token
        padded_tokens = [self.START_TOKEN, self.START_TOKEN] + tokens + [self.END_TOKEN]
        
        # Count trigrams: for each position i, count (tokens[i], tokens[i+1], tokens[i+2])
        for i in range(len(padded_tokens) - 2):
            w1 = padded_tokens[i]
            w2 = padded_tokens[i + 1]
            w3 = padded_tokens[i + 2]
            self.counts[w1][w2][w3] += 1
        
        self.trained = True

    def _get_next_word_probabilities(self, w1, w2):
        """
        Gets the probability distribution for the next word given context (w1, w2).
        
        Args:
            w1 (str): First word in context
            w2 (str): Second word in context
            
        Returns:
            dict: Dictionary mapping words to their probabilities
        """
        # Get all possible next words for this context
        next_word_counts = self.counts.get(w1, {}).get(w2, {})
        
        if not next_word_counts:
            return {}
        
        # Calculate total count for normalization
        total_count = sum(next_word_counts.values())
        
        # Convert counts to probabilities
        probabilities = {word: count / total_count for word, count in next_word_counts.items()}
        
        return probabilities

    def _sample_next_word(self, probabilities):
        """
        Samples the next word from a probability distribution.
        
        Args:
            probabilities (dict): Dictionary mapping words to probabilities
            
        Returns:
            str: Sampled word
        """
        if not probabilities:
            return self.END_TOKEN
        
        words = list(probabilities.keys())
        weights = list(probabilities.values())
        
        # Use weighted random choice
        return random.choices(words, weights=weights, k=1)[0]

    def generate(self, max_length=50):
        """
        Generates new text using the trained trigram model.

        Args:
            max_length (int): The maximum length of the generated text.

        Returns:
            str: The generated text.
        """
        if not self.trained:
            return ""
        
        # Check if model has any trigrams
        if not self.counts:
            return ""
        
        # Start with two start tokens
        generated = [self.START_TOKEN, self.START_TOKEN]
        
        # Generate words until we hit END_TOKEN or max_length
        for _ in range(max_length):
            # Get the last two words as context
            w1 = generated[-2]
            w2 = generated[-1]
            
            # Handle unknown words in context (shouldn't happen in generation, but safety check)
            if w1 not in self.counts or w2 not in self.counts.get(w1, {}):
                break
            
            # Get probability distribution for next word
            probabilities = self._get_next_word_probabilities(w1, w2)
            
            if not probabilities:
                break
            
            # Sample next word
            next_word = self._sample_next_word(probabilities)
            
            # Stop if we hit the end token
            if next_word == self.END_TOKEN:
                break
            
            generated.append(next_word)
        
        # Remove start tokens and join
        generated_words = [w for w in generated if w != self.START_TOKEN]
        
        # Capitalize first letter of first word
        if generated_words:
            generated_words[0] = generated_words[0].capitalize()
        
        return " ".join(generated_words)
