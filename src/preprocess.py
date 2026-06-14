import os
import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords

# Download NLTK stopwords silently
nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))

def find_file(filename):
    """Dynamically locates target dataset files in the root or data directory."""
    if os.path.exists(filename):
        return filename
    path_in_data = os.path.join("data", filename)
    if os.path.exists(path_in_data):
        return path_in_data
    return None

def clean_text(text):
    """
    Applies aggressive regex filtering to strip out structural shortcuts 
    like wire service stamps, metadata, punctuation, URLs, and numeric noise.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. BIAS STRIPPING STEP
    # Removes wire service headers at the start of text blocks.
    # e.g., matches "WASHINGTON (Reuters) - ", "SEATTLE/WASHINGTON (Reuters) — "
    text = re.sub(r'^[A-Za-z\s,/.—\-]+ \((Reuters|reuters|REUTERS)\)\s*[-—:\s]*', '', text)
    
    # Removes standalone mentions of the agency anywhere else in the document
    text = re.sub(r'\b(Reuters|reuters|REUTERS)\b', '', text)
    
    # 2. Text Normalization
    text = text.lower()
    
    # 3. Remove metadata inside square brackets
    text = re.sub(r'\[.*?\]', '', text)
    
    # 4. Remove URLs and Hyperlinks
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 5. Remove HTML tags
    text = re.sub(r'<.*?>+', '', text)
    
    # 6. Remove standard punctuation marks
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    
    # 7. Convert newlines to spaces
    text = re.sub(r'\n', ' ', text)
    
    # 8. Eliminate tokens containing digits
    text = re.sub(r'\w*\d\w*', '', text)
    
    # 9. Split, filter stopwords, and reconstruct text string
    words = text.split()
    clean_words = [word for word in words if word not in STOPWORDS]
    
    return " ".join(clean_words)

def prepare_dataset():
    """Processes datasets by merging columns and applying the updated cleaning pipeline."""
    true_path = find_file("True.csv")
    fake_path = find_file("Fake.csv")
    
    if not true_path or not fake_path:
        raise FileNotFoundError(
            "Could not locate 'True.csv' or 'Fake.csv' in root or data/ paths. "
            "Ensure data source arrays are properly staged."
        )
        
    print(f"📦 Ingesting True dataset: {true_path}")
    df_true = pd.read_csv(true_path)
    print(f"📦 Ingesting Fake dataset: {fake_path}")
    df_fake = pd.read_csv(fake_path)
    
    df_true['label'] = 1
    df_fake['label'] = 0
    
    print("🔀 Merging text structures into a single framework...")
    df_merged = pd.concat([df_true, df_fake], axis=0).reset_index(drop=True)
    df_merged = df_merged.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("📝 Stitching headline fields to text arrays...")
    df_merged['total_text'] = df_merged['title'].fillna('') + " " + df_merged['text'].fillna('')
    df_cleaned = df_merged[['total_text', 'label']].copy()
    
    print("🧼 Scrubbing text frames (removing dateline tokens and shortcuts)...")
    df_cleaned['total_text'] = df_cleaned['total_text'].apply(clean_text)
    
    # Filter out empty records
    df_cleaned = df_cleaned[df_cleaned['total_text'].str.strip() != ""]
    
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "cleaned_news.csv")
    df_cleaned.to_csv(output_path, index=False)
    print(f"✅ Success! Non-biased structured dataset saved to: {output_path}")

if __name__ == "__main__":
    prepare_dataset()