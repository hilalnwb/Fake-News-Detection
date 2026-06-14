import os
import pickle
import pandas as pd
import streamlit as st
from src.preprocess import clean_text

# Set clear page layout configuration for a professional look
st.set_page_config(
    page_title="Fake News Detection Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_all_models():
    """Loads the shared text vectorizer and all 4 trained model weight assets."""
    vectorizer_path = os.path.join("models", "vectorizer.pkl")
    model_names = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"]
    
    if not os.path.exists(vectorizer_path):
        return None, {}
        
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
        
    loaded_models = {}
    for name in model_names:
        m_path = os.path.join("models", f"{name}.pkl")
        if os.path.exists(m_path):
            with open(m_path, "rb") as f:
                # Store with user-friendly formatted title strings
                loaded_models[name.replace("_", " ").title()] = pickle.load(f)
                
    return vectorizer, loaded_models

# Initialize backend models
vectorizer, model_dict = load_all_models()

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.title("System Control Panel")
st.sidebar.markdown("---")

if vectorizer and len(model_dict) == 4:
    st.sidebar.success("● All 4 Engines Online")
    st.sidebar.markdown("### Active Ecosystem")
    for m_name in model_dict.keys():
        st.sidebar.write(f"🔹 {m_name}")
else:
    st.sidebar.error("❌ Engines Incomplete")
    st.sidebar.warning("Please ensure you have executed 'python src/train.py' to compile all 4 model asset archives.")

# --- MAIN GRAPHICAL INTERFACE ---
st.title("Multi-Model Fake News Detection")
st.markdown("This system checks if an article is real or fake by looking at its unique word choices, punctuation, and overall writing style. Instead of relying on just one algorithm's opinion, it passes the text through four different smart models at the same time, letting them vote on the final result to give you the most reliable and accurate verdict possible.")
st.markdown("---")

if not vectorizer or not model_dict:
    st.error("System initialization configurations are missing inside the models/ directory.")
else:
    # Dedicated interactive section placed directly on the main layout canvas
    st.subheader("Live Text Inference Pipeline")
    st.write("Provide an explicit headline and content body below to run the multi-classifier matrix.")
    
    article_title = st.text_input(
        "Article Headline / Title", 
        placeholder="e.g., Global Trade Ministers Convene to Address Supply Chain Infrastructure..."
    )
    
    article_body = st.text_area(
        "Article Content / Body Text", 
        placeholder="Paste the complete text body context here...", 
        height=200
    )
    
    if st.button("Run Comparative Analysis", type="primary"):
        if not article_title.strip() and not article_body.strip():
            st.warning("Please supply word tokens in the title or text body before running predictions.")
        else:
            with st.spinner("Synchronizing feature vectors and polling model consensus..."):
                # Weave the independent title and body together into a single feature stream
                combined_input = f"{article_title} {article_body}"
                processed_text = clean_text(combined_input)
                vectorized_matrix = vectorizer.transform([processed_text])
                
                results_data = []
                true_votes = 0
                
                # Interrogate each classifier in the dictionary
                for name, model in model_dict.items():
                    pred = model.predict(vectorized_matrix)[0]
                    prob = model.predict_proba(vectorized_matrix)[0] if hasattr(model, "predict_proba") else [0.0, 0.0]
                    
                    verdict = "✅ True News" if pred == 1 else "❌ Fake News"
                    confidence_score = f"{prob[1]*100:.2f}%" if pred == 1 else f"{prob[0]*100:.2f}%"
                    
                    if pred == 1:
                        true_votes += 1
                        
                    results_data.append({
                        "Classifier Model Name": name,
                        "Engine Verdict": verdict,
                        "Certainty Factor": confidence_score
                    })
                
                # Render the final democracy metric score blocks
                st.markdown("### Consolidated Verdict Consensus")
                if true_votes >= 3:
                    st.success(f"🏆 Overall Verdict: NOT FAKE ({true_votes}/4 Models Confirmed Validity)")
                    st.balloons()
                elif true_votes <= 1:
                    st.error(f"🚨 Overall Verdict: FAKE NEWS (Only {true_votes}/4 Models Signalled Credibility)")
                else:
                    st.warning(f"⚖️ Split Decision: ({true_votes} Voted True | {4-true_votes} Voted Fake)")
                
                # Display the structured breakdown table grid
                st.markdown("#### Classifier Breakdown Analysis")
                st.table(pd.DataFrame(results_data))