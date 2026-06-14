import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

def find_file(filename):
    if os.path.exists(filename):
        return filename
    path_in_data = os.path.join("data", filename)
    if os.path.exists(path_in_data):
        return path_in_data
    return None

def train_and_save_all_models():
    cleaned_data_path = find_file("cleaned_news.csv")
    if not cleaned_data_path:
        raise FileNotFoundError("Missing processed text matrix. Please run 'src/preprocess.py' first!")
        
    print(f"📖 Loading clean datasets: {cleaned_data_path}")
    df = pd.read_csv(cleaned_data_path)
    df['total_text'] = df['total_text'].fillna('')
    
    X = df['total_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("🧮 Transforming vocabulary spaces via TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    
    os.makedirs("models", exist_ok=True)
    
    with open(os.path.join("models", "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
        
    print("\n🚀 Beginning training loop for the 4 classifiers...")
    print("="*50)
    
    for name, model in models.items():
        print(f"🔄 Training model: {name}...")
        model.fit(X_train_tfidf, y_train)
        
        predictions = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, predictions)
        print(f"📊 {name} Structural Accuracy: {acc*100:.2f}%")
        
        # Save individual model states safely
        file_safe_name = name.lower().replace(" ", "_") + ".pkl"
        with open(os.path.join("models", file_safe_name), "wb") as f:
            pickle.dump(model, f)
            
    print("="*50)
    print("✅ All 4 non-biased model pipelines successfully compiled inside 'models/'!")

if __name__ == "__main__":
    train_and_save_all_models()