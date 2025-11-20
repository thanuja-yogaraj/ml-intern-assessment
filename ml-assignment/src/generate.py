"""
Script to train and generate text using the TrigramModel.
Can use either the example corpus or download from Project Gutenberg.
"""
import os
import sys
from ngram_model import TrigramModel
from utils import download_and_save_gutenberg_text, extract_gutenberg_text, get_gutenberg_url

def main():
    """
    Main function to train and generate text.
    Usage:
        python generate.py                    # Uses example corpus
        python generate.py alice             # Downloads Alice in Wonderland
        python generate.py pride             # Downloads Pride and Prejudice
        python generate.py frankenstein      # Downloads Frankenstein
        python generate.py tale              # Downloads A Tale of Two Cities
    """
    # Create a new TrigramModel
    model = TrigramModel()
    
    # Check if a book name is provided as command line argument
    if len(sys.argv) > 1:
        book_name = sys.argv[1]
        print(f"Using book: {book_name}")
        
        # Try to download from Project Gutenberg
        url = get_gutenberg_url(book_name)
        if url:
            print(f"Downloading from Project Gutenberg...")
            text = extract_gutenberg_text(url)
            if text:
                print(f"Successfully extracted text ({len(text)} characters)")
            else:
                print("Failed to extract text. Using example corpus instead.")
                # Fall back to example corpus
                corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "example_corpus.txt")
                with open(corpus_path, "r", encoding='utf-8') as f:
                    text = f.read()
        else:
            print(f"Book '{book_name}' not found. Using example corpus instead.")
            corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "example_corpus.txt")
            with open(corpus_path, "r", encoding='utf-8') as f:
                text = f.read()
    else:
        # Use example corpus
        print("Using example corpus...")
        corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "example_corpus.txt")
        with open(corpus_path, "r", encoding='utf-8') as f:
            text = f.read()
    
    # Train the model
    print("Training the model...")
    model.fit(text)
    print("Training complete!")
    
    # Generate new text
    print("\n" + "="*60)
    print("Generated Text:")
    print("="*60)
    generated_text = model.generate(max_length=100)
    print(generated_text)
    print("="*60)
    
    # Generate a few more samples
    print("\nAdditional samples:")
    for i in range(3):
        print(f"\nSample {i+1}:")
        print(model.generate(max_length=50))

if __name__ == "__main__":
    main()
