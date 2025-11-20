"""
Utility functions for text extraction and cleaning from Project Gutenberg.
"""
import re
import urllib.request
from typing import Optional

def extract_gutenberg_text(url: str) -> str:
    """
    Extracts and cleans text from a Project Gutenberg URL.
    
    Removes the Gutenberg header and footer that contain metadata.
    
    Args:
        url (str): URL to the Project Gutenberg text file
        
    Returns:
        str: Cleaned text content
    """
    try:
        with urllib.request.urlopen(url) as response:
            text = response.read().decode('utf-8')
        
        # Project Gutenberg texts have a standard header and footer
        # Header typically ends with "*** START OF"
        # Footer typically starts with "*** END OF"
        
        # Find the start marker
        start_marker = "*** START OF"
        start_idx = text.find(start_marker)
        if start_idx != -1:
            # Find the next newline after the marker
            start_idx = text.find('\n', start_idx) + 1
        
        # Find the end marker
        end_marker = "*** END OF"
        end_idx = text.find(end_marker)
        if end_idx != -1:
            # Find the previous newline before the marker
            end_idx = text.rfind('\n', 0, end_idx)
        
        # Extract the main text
        if start_idx != -1 and end_idx != -1:
            text = text[start_idx:end_idx]
        elif start_idx != -1:
            text = text[start_idx:]
        elif end_idx != -1:
            text = text[:end_idx]
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Preserve paragraph breaks
        
        return text.strip()
    
    except Exception as e:
        print(f"Error extracting text from {url}: {e}")
        return ""

def get_gutenberg_url(book_name: str) -> Optional[str]:
    """
    Returns the Project Gutenberg URL for a popular book.
    
    Args:
        book_name (str): Name of the book (e.g., "alice", "pride", "frankenstein", "tale")
        
    Returns:
        str: URL to the text file, or None if book not found
    """
    book_urls = {
        "alice": "https://www.gutenberg.org/files/11/11-0.txt",
        "pride": "https://www.gutenberg.org/files/1342/1342-0.txt",
        "frankenstein": "https://www.gutenberg.org/files/84/84-0.txt",
        "tale": "https://www.gutenberg.org/files/98/98-0.txt"
    }
    
    book_name_lower = book_name.lower()
    for key, url in book_urls.items():
        if key in book_name_lower:
            return url
    
    return None

def download_and_save_gutenberg_text(book_name: str, output_path: str) -> bool:
    """
    Downloads text from Project Gutenberg and saves it to a file.
    
    Args:
        book_name (str): Name of the book to download
        output_path (str): Path where to save the text file
        
    Returns:
        bool: True if successful, False otherwise
    """
    url = get_gutenberg_url(book_name)
    if not url:
        print(f"Book '{book_name}' not found in available books.")
        print("Available books: alice, pride, frankenstein, tale")
        return False
    
    print(f"Downloading {book_name} from Project Gutenberg...")
    text = extract_gutenberg_text(url)
    
    if not text:
        print("Failed to extract text.")
        return False
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Text saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error saving text: {e}")
        return False
