# Multi-Model Fake News Detection
Fake News Detection is an automated natural language processing (NLP) and machine learning task designed to evaluate and verify the credibility of textual content. It analyzes how an article is written. It breaks down things like grammar choices, emotional tone, and sentence patterns to guess whether a story is real or made up.

<img width="1920" height="880" alt="Image" src="https://github.com/user-attachments/assets/6f540d3a-8239-4e1a-9b4f-f4a6fa190c86" />

## System Models & Estimators Breakdown

The training architecture maps cleaned text features across four distinct supervised learning models. This allows the platform to verify content from multiple algorithmic angles rather than relying on a single classifier:

### 1. Logistic Regression (L2)
- **How it works:** Serves as the high-speed linear baseline. It applies a regularized logistic function to calculate continuous probability metrics across the 5,000-dimensional sparse vocabulary matrix. It determines classification boundaries by evaluating the global weight distribution of individual tokens.
- **Strengths:** Highly resilient against overfitting in high-dimensional sparse spaces when properly regularized.

### 2. Decision Tree Classifier
- **How it works:** A non-linear baseline estimator that builds sequential rule-based decision nodes based on token presence thresholds. It splits the vocabulary space recursively to maximize information gain.
- **Strengths:** Excellent structural interpretability, mapping exactly which key words cause a document to pivot toward a suspect classification.

### 3. Random Forest Classifier
- **How it works:** An ensemble bagging architecture that constructs 100 independent decision trees using random subsets of features and training data splits. The final output combines the individual tree boundaries via majority voting.
- **Strengths:** Drastically lowers prediction variance and counteracts the typical overfitting issues of single decision trees.

### 4. Gradient Boosting Classifier
- **How it works:** An advanced sequential boosting ensemble model. Instead of training estimators in isolation, it builds trees sequentially. Each new tree focuses on correcting the residual classification errors made by the previous trees.
- **Strengths:** Highly accurate; creates tightly optimized decision boundaries for complex or ambiguous text compositions.

<img width="1920" height="880" alt="Image" src="https://github.com/user-attachments/assets/21c27aa7-5615-4e81-aead-8c13daa71409" />

## System Process Workflow

The system is divided into two separate processing pipelines: Offline Feature Processing & Model Compilation and Live Real-Time User Inference.

```
[Phase 1: Offline Training Pipeline]
Raw Data (True/Fake CSVs) -> Regex Preprocessing -> TF-IDF Vectorization -> Model Training -> Serialized Pickles (.pkl)
        
[Phase 2: Live Inference UI]
User Content Input -> Text Cleaning -> TF-IDF Matrix Transformation -> Multi-Model Vote -> Prediction Verdict
```

### 1. Data Cleaning & Bias Scrubbing
The ingestion layer cleans the text using regular expressions to strip out formatting noise. Critically, it deletes systemic datelines and wire-service stamps, such as starting headers like "WASHINGTON (Reuters) -". This step prevents the machine learning models from learning shortcuts to authenticity instead of evaluating the language itself. It also eliminates URLs, HTML markup, digits, and generic stop words.

### 2. Space Transformation & Feature Extraction
The vocabulary space is converted into numbers using a Term Frequency-Inverse Document Frequency (TF-IDF) vectorizer layer restricted to the top 5,000 most discriminative features. This downscales the document strings into standardized numerical vectors.

### 3. Multi-Classifier Consensus Polling
When a user submits text to the web interface, the system transforms the input string and runs it through all four serialized classifiers simultaneously. The engine counts the individual votes. If three or more engines confirm credibility, the application outputs a validated status.

---

## Repository Workspace Structure

```text
fakenews-detection/
│
├── data/                    # Storage directory for source datasets (Git-ignored)
│   ├── True.csv             # Raw authentic news articles from Kaggle
│   ├── Fake.csv             # Raw deceptive news articles from Kaggle
│   └── cleaned_news.csv     # Merged, scrubbed non-biased text matrix
│
├── models/                  # Staging folder for compiled binary weights (Git-ignored)
│   ├── vectorizer.pkl       # Fitted 5,000-feature TF-IDF matrix configuration
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── gradient_boosting.pkl
│
├── src/
│   ├── preprocess.py        # Ingestion engine and text normalization regex rules
│   └── train.py             # Data partition splits and multi-model training loops
│
├── app.py                   # Terminal CLI program and bulk file evaluation utility
├── dashboard.py             # Live Graphical Interface Web Application
└── requirements.txt         # Version-controlled Python package dependencies
```

---

## Step-by-Step Installation & Reproducibility Guide

Because the training datasets and compiled machine learning binary weights (.pkl) exceed standard file size tracking limits, you must configure your workspace environment and compile the models locally.

### 1. Clone Workspace & Initialize Environment

Clone this project repository down to your computer workspace, navigate into the directory, and set up an isolated Python 3.12 virtual environment:

**On Windows (PowerShell):**

```powershell
# Create virtual environment environment path
python -m venv venv

# Activate execution environment tracking
.\venv\Scripts\Activate.ps1
```

**On macOS / Linux (Terminal):**

```bash
# Create virtual environment environment path
python3 -m venv venv

# Activate execution environment tracking
source venv/bin/activate
```

*Your terminal prompt will display a `(venv)` prefix once successfully initialized.*

### 2. Install Python Package Requirements

Upgrade your system package installer and install all requirements, including data processing libraries and modeling systems:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Stage the Core Dataset Files

1. Navigate to your web browser and download the source datasets from Kaggle: [Fake News Detection Datasets](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets).
2. Create a folder named `data/` in the absolute root directory of your project folder.
3. Extract the zip archive and place `True.csv` and `Fake.csv` directly into the `data/` directory.

### 4. Run the Processing Pipeline

Execute the preprocessing engine script to clean the text frames, drop metadata artifacts, merge files, and save the balanced framework matrix:

```bash
python src/preprocess.py
```

### 5. Train and Serialize the Models

Execute the training script to split the dataset, fit your TF-IDF feature space, and compile all four underlying machine learning models:

```bash
python src/train.py
```

When finished, the script will output the accuracy metrics achieved by each model and populate the `models/` directory with five serialized `.pkl` asset archives.

---

## Running the User Interfaces

Once your backend models have successfully compiled, you can interact with the system using either of two interfaces:

### Interface A: Launch the Web UI Studio (Streamlit App)

To launch the graphical web dashboard to visualize confidence charts and track consensus polling, run:

```bash
python -m streamlit run dashboard.py
```

The terminal will spin up a local network interface container, spawning a browser tab at `http://localhost:8501`.

### Interface B: Run the Command Line Utility (CLI App)

To verify a news string directly within your terminal window, or to validate bulk arrays using a test CSV file, execute:

```bash
python app.py
```

The script will display an operational menu selection layout:

1. **Interactive Custom Verification:** Paste an article headline and body to compute exact prediction outcomes across your baseline parameters.
2. **Bulk File Validation:** Searches for an explicit `manual_testing.csv` layout to execute a comprehensive batch performance evaluation, outputting precision, recall, and F1-score classification matrices.
