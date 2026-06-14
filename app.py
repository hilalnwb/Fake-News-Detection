import os
import pickle
import pandas as pd
from src.preprocess import clean_text
from sklearn.metrics import accuracy_score, classification_report

def find_file(filename):
    if os.path.exists(filename):
        return filename
    path_in_data = os.path.join("data", filename)
    if os.path.exists(path_in_data):
        return path_in_data
    return None

def load_artifacts():
    model_path = os.path.join("models", "best_model.pkl")
    vectorizer_path = os.path.join("models", "vectorizer.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            "Missing system files! Please ensure you have run 'python src/train.py' first."
        )
        
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    return vectorizer, model

def predict_single_article(vectorizer, model):
    print("\n--- 🕵️ Single Article Manual Verification ---")
    title = input("Enter Article Headline: ")
    text_body = input("Enter Article Content Body: ")
    
    combined_input = f"{title} {text_body}"
    cleaned_input = clean_text(combined_input)
    
    if not cleaned_input.strip():
        print("⚠️ Input text contains insufficient context.")
        return
        
    vectorized_input = vectorizer.transform([cleaned_input])
    prediction = model.predict(vectorized_input)[0]
    probability = model.predict_proba(vectorized_input)[0] if hasattr(model, "predict_proba") else None
    
    result_label = "✅ NOT FAKE (True News)" if prediction == 1 else "🚨 FAKE NEWS"
    print("\n" + "="*40)
    print(f"🔮 Prediction Verdict: {result_label}")
    if probability is not None:
        print(f"📊 Confidence -> Fake: {probability[0]*100:.2f}% | True: {probability[1]*100:.2f}%")
    print("="*40)

def evaluate_manual_testing_file(vectorizer, model):
    file_path = find_file("manual_testing.csv")
    
    if not file_path:
        print("❌ Error: Could not locate 'manual_testing.csv' in workspace root or data/ folder.")
        return
        
    print(f"\n📂 Loading '{file_path}' for bulk validation evaluation...")
    df = pd.read_csv(file_path)
    
    if 'class' not in df.columns or 'text' not in df.columns or 'title' not in df.columns:
        print("❌ Error: File is missing required columns ('title', 'text', 'class').")
        return
        
    print("🧼 Processing validation text arrays...")
    df['total_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
    df['cleaned_text'] = df['total_text'].apply(clean_text)
    df = df[df['cleaned_text'].str.strip() != ""]
    
    X_manual = df['cleaned_text']
    y_manual = df['class']
    
    X_manual_tfidf = vectorizer.transform(X_manual)
    predictions = model.predict(X_manual_tfidf)
    
    acc = accuracy_score(y_manual, predictions)
    print("\n" + "="*50)
    print(f"📊 Bulk Evaluation Accuracy on Manual Test File: {acc*100:.2f}%")
    print("="*50)
    print(classification_report(y_manual, predictions, target_names=["Fake", "True"]))
    print("="*50)

def main():
    print("🤖 Fake News Detection System Interface")
    try:
        vectorizer, model = load_artifacts()
    except Exception as e:
        print(e)
        return
        
    while True:
        print("\nSelect an operational mode:")
        print("1. Verify a single custom article (Interactive Mode)")
        print("2. Run bulk test on 'manual_testing.csv' (Validation Mode)")
        print("3. Exit Application")
        
        choice = input("Enter selection (1/2/3): ").strip()
        
        if choice == '1':
            predict_single_article(vectorizer, model)
        elif choice == '2':
            evaluate_manual_testing_file(vectorizer, model)
        elif choice == '3':
            print("👋 Exiting system. Goodbye!")
            break
        else:
            print("⚠️ Invalid entry.")

if __name__ == "__main__":
    main()