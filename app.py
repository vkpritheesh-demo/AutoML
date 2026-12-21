import os
import uuid
import json
import logging
import pandas as pd
import numpy as np
import pickle
import io
import re
import zipfile
import google.generativeai as genai
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS

# --- ML IMPORTS ---
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") 
genai.configure(api_key=GEMINI_API_KEY)

app = Flask(__name__, template_folder='.', static_folder='.')
app.secret_key = os.urandom(24)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- IN-MEMORY STORAGE ---
user_sessions = {}

def get_session(uid=None):
    if not uid:
        uid = request.headers.get('X-Session-ID')
    if not uid:
        uid = str(uuid.uuid4())
    if uid not in user_sessions:
        user_sessions[uid] = {"step": 0}
    return uid, user_sessions[uid]

# --- CODE GENERATION TEMPLATES ---
# NOTE: using r""" (raw strings) to prevent invalid escape sequence warnings for \s
TRAIN_TEMPLATE = r"""
import pandas as pd
import numpy as np
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from {module} import {class_name}

# 1. Configuration
DATA_FILE = 'dataset.csv' # Replace with your file
TEXT_COL = '{text_col}'
TARGET_COL = '{target_col}'

# 2. Preprocessing Function
def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# 3. Load Data
print("Loading data...")
df = pd.read_csv(DATA_FILE)
df = df.dropna(subset=[TEXT_COL, TARGET_COL])
df['cleaned_text'] = df[TEXT_COL].apply(clean_text)

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], df[TARGET_COL], test_size=0.2, random_state=42
)

# 5. Define Pipeline (Best Model: {model_name})
pipeline = Pipeline([
    ('vect', TfidfVectorizer(max_features=5000)),
    ('clf', {constructor})
])

# 6. Train
print("Training model...")
pipeline.fit(X_train, y_train)

# 7. Evaluate
accuracy = pipeline.score(X_test, y_test)
print(f"Model trained. Accuracy: {{accuracy:.2f}}")

# 8. Save
with open('model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
print("Model saved to model.pkl")
"""

PREDICT_TEMPLATE = r"""
import pickle
import re

# 1. Preprocessing (Must match training)
def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# 2. Load Model
print("Loading model...")
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# 3. Predict
def predict(text):
    cleaned = clean_text(text)
    prediction = model.predict([cleaned])[0]
    
    # Get confidence if available
    confidence = 0.0
    if hasattr(model.named_steps['clf'], 'predict_proba'):
        confidence = max(model.named_steps['clf'].predict_proba([cleaned])[0])
        
    return prediction, confidence

if __name__ == "__main__":
    while True:
        user_input = input("\nEnter text to classify (or 'q' to quit): ")
        if user_input.lower() == 'q': break
        
        pred, conf = predict(user_input)
        print(f"Prediction: {{pred}} (Confidence: {{conf:.2f}})")
"""

# --- HELPER FUNCTIONS ---
def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def get_dataset_meta(df, task):
    """Use Gemini to identify columns if possible, else heuristic."""
    try:
        if GEMINI_API_KEY:
            model = genai.GenerativeModel("gemini-2.5-flash-preview-09-2025")
            columns = list(df.columns)
            sample = df.head(2).to_dict(orient='records')
            prompt = f"""
            Analyze this dataset for a user task: "{task}".
            Columns: {columns}. Sample: {sample}.
            Identify the 'text_column' (input) and 'target_column' (label).
            Return JSON: {{ "text_column": "name", "target_column": "name" }}
            """
            response = model.generate_content(prompt)
            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
    except Exception as e:
        logger.warning(f"Gemini failed, using heuristics: {e}")
    
    text_col = next((c for c in df.columns if df[c].dtype == 'object'), df.columns[0])
    target_col = next((c for c in df.columns if c != text_col), df.columns[-1])
    return {"text_column": text_col, "target_column": target_col}

# --- ROUTES ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def step1_upload():
    if 'file' not in request.files: return jsonify({"error": "No file"}), 400
    file = request.files['file']
    
    try:
        uid, store = get_session()
        # Handle Excel or CSV
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
            
        df = df.head(5000) # Limit for demo
        
        store['raw_df'] = df
        store['filename'] = file.filename
        store['step'] = 1
        
        return jsonify({
            "session_id": uid,
            "message": "Dataset uploaded successfully.",
            "rows": len(df),
            "columns": list(df.columns),
            "preview": df.head(3).to_dict(orient='records')
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/preprocess', methods=['POST'])
def step2_preprocess():
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'raw_df' not in store: return jsonify({"error": "No data found"}), 400
    
    task = request.json.get('task', 'Classification')
    
    try:
        df = store['raw_df'].copy()
        
        meta = get_dataset_meta(df, task)
        text_col = meta['text_column']
        target_col = meta['target_column']
        store['meta'] = meta
        
        initial_count = len(df)
        df = df.dropna(subset=[text_col, target_col])
        df['cleaned_text'] = df[text_col].apply(clean_text)
        df = df[df['cleaned_text'].str.len() > 2]
        
        final_count = len(df)
        
        # Determine problem type (Binary/Multi-class)
        unique_labels = df[target_col].nunique()
        store['problem_type'] = 'binary' if unique_labels == 2 else 'multiclass'
        
        X_train, X_test, y_train, y_test = train_test_split(
            df['cleaned_text'], df[target_col], test_size=0.2, random_state=42
        )
        
        store['clean_df'] = df
        store['split_data'] = (X_train, X_test, y_train, y_test)
        store['step'] = 2
        
        return jsonify({
            "status": "success",
            "meta": meta,
            "stats": {
                "original_rows": initial_count,
                "rows_removed": initial_count - final_count,
                "training_samples": len(X_train),
                "testing_samples": len(X_test),
                "classes": unique_labels
            },
            "preview_clean": df[[text_col, 'cleaned_text', target_col]].head(2).to_dict(orient='records')
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/train', methods=['POST'])
def step3_train():
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'split_data' not in store: return jsonify({"error": "Preprocess first"}), 400
    
    X_train, X_test, y_train, y_test = store['split_data']
    
    # Advanced: Candidates with Hyperparams for GridSearch
    candidates = [
        {
            "name": "Logistic Regression", 
            "estimator": LogisticRegression(max_iter=1000),
            "params": {'clf__C': [0.1, 1, 10]},
            "module": "sklearn.linear_model",
            "class_name": "LogisticRegression"
        },
        {
            "name": "Linear SVM", 
            "estimator": LinearSVC(dual='auto', max_iter=1000),
            "params": {'clf__C': [0.1, 1, 10]},
            "module": "sklearn.svm",
            "class_name": "LinearSVC"
        },
        {
            "name": "Naive Bayes", 
            "estimator": MultinomialNB(),
            "params": {'clf__alpha': [0.1, 1.0]},
            "module": "sklearn.naive_bayes",
            "class_name": "MultinomialNB"
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(n_estimators=50), # Keeping it light for demo
            "params": {}, # No grid search for RF to save time in demo
            "module": "sklearn.ensemble",
            "class_name": "RandomForestClassifier"
        }
    ]
    
    leaderboard = []
    best_f1 = -1
    
    try:
        for cand in candidates:
            pipeline = Pipeline([
                ('vect', TfidfVectorizer(max_features=5000)),
                ('clf', cand['estimator'])
            ])
            
            # Simple Grid Search if params exist
            if cand['params']:
                search = GridSearchCV(pipeline, cand['params'], cv=3, scoring='f1_weighted', n_jobs=1)
                search.fit(X_train, y_train)
                best_estimator = search.best_estimator_
                best_params = search.best_params_
            else:
                best_estimator = pipeline
                best_estimator.fit(X_train, y_train)
                best_params = {}

            preds = best_estimator.predict(X_test)
            f1 = f1_score(y_test, preds, average='weighted')
            acc = accuracy_score(y_test, preds)
            
            leaderboard.append({
                "model": cand['name'],
                "accuracy": round(acc * 100, 2),
                "f1": round(f1 * 100, 2),
                "params": str(best_params)
            })
            
            if f1 > best_f1:
                best_f1 = f1
                store['model'] = best_estimator
                store['best_model_info'] = cand
                store['best_model_name'] = cand['name']
                # Store constructor string for code generation
                # Reconstruct the constructor string with best params
                final_clf = best_estimator.named_steps['clf']
                store['best_clf_repr'] = str(final_clf) 
        
        store['step'] = 3
        leaderboard.sort(key=lambda x: x['f1'], reverse=True)
        
        return jsonify({
            "status": "success",
            "leaderboard": leaderboard,
            "best_model": store['best_model_name']
        })
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/evaluate', methods=['GET'])
def step4_evaluate():
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'model' not in store: return jsonify({"error": "Train first"}), 400
    
    _, X_test, _, y_test = store['split_data']
    model = store['model']
    
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    labels = sorted(list(set(y_test)))
    report = classification_report(y_test, preds, output_dict=True)
    
    store['step'] = 4
    return jsonify({
        "confusion_matrix": cm.tolist(),
        "labels": [str(l) for l in labels],
        "report": report
    })

@app.route('/api/test', methods=['POST'])
def step5_test():
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    text = request.json.get('text')
    
    if not store or 'model' not in store: return jsonify({"error": "Model not ready"}), 400
    
    clean_input = clean_text(text)
    model = store['model']
    
    pred = model.predict([clean_input])[0]
    conf = 0.0
    if hasattr(model.named_steps['clf'], 'predict_proba'):
        try:
            conf = max(model.named_steps['clf'].predict_proba([clean_input])[0])
        except: pass
    
    store['last_pred_text'] = clean_input
    store['last_pred_label'] = pred
    store['step'] = 5
    
    return jsonify({
        "prediction": str(pred),
        "confidence": round(conf * 100, 2)
    })

@app.route('/api/code_preview', methods=['GET'])
def get_code_preview():
    """Returns the code strings for preview before download"""
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'model' not in store: return jsonify({"error": "No model trained"}), 400
    
    info = store['best_model_info']
    meta = store['meta']
    
    # Generate Training Code
    train_code = TRAIN_TEMPLATE.format(
        module=info['module'],
        class_name=info['class_name'],
        text_col=meta['text_column'],
        target_col=meta['target_column'],
        model_name=info['name'],
        constructor=store['best_clf_repr']
    )
    
    # Generate Predict Code
    predict_code = PREDICT_TEMPLATE
    
    return jsonify({
        "training_code": train_code,
        "inference_code": predict_code
    })

@app.route('/api/download_bundle', methods=['GET'])
def step6_download_bundle():
    """Generates a ZIP with Model + Train Script + Predict Script + Requirements"""
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'model' not in store: return jsonify({"error": "No model"}), 400
    
    try:
        # 1. Create Model Pickle
        model_buffer = io.BytesIO()
        pickle.dump(store['model'], model_buffer)
        model_buffer.seek(0)
        
        # 2. Generate Scripts
        info = store['best_model_info']
        meta = store['meta']
        
        train_code = TRAIN_TEMPLATE.format(
            module=info['module'],
            class_name=info['class_name'],
            text_col=meta['text_column'],
            target_col=meta['target_column'],
            model_name=info['name'],
            constructor=store['best_clf_repr']
        )
        
        predict_code = PREDICT_TEMPLATE
        
        requirements = f"""pandas\nnumpy\nscikit-learn\n"""

        # 3. Zip it all
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            zip_file.writestr('model.pkl', model_buffer.read())
            zip_file.writestr('train_model.py', train_code)
            zip_file.writestr('inference.py', predict_code)
            zip_file.writestr('requirements.txt', requirements)
            zip_file.writestr('README.txt', "1. Install requirements: pip install -r requirements.txt\n2. Run inference: python inference.py")
            
        zip_buffer.seek(0)
        
        return send_file(
            zip_buffer,
            as_attachment=True,
            download_name='ml_deployment_package.zip',
            mimetype='application/zip'
        )
    except Exception as e:
        logger.error(f"Zip gen failed: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/xai', methods=['GET'])
def step7_xai():
    uid = request.headers.get('X-Session-ID')
    store = user_sessions.get(uid)
    if not store or 'model' not in store: return jsonify({"error": "No model"}), 400
    
    model = store['model']
    vect = model.named_steps['vect']
    clf = model.named_steps['clf']
    feature_names = vect.get_feature_names_out()
    
    global_feats = []
    
    # Handle different model types for feature importance
    if hasattr(clf, 'coef_'):
        # Linear models (Logistic, SVM)
        coefs = clf.coef_[0]
        top_indices = np.argsort(abs(coefs))[-10:] # Top absolute magnitude
        for i in top_indices:
            global_feats.append({"word": feature_names[i], "score": float(coefs[i])})
            
    elif hasattr(clf, 'feature_importances_'):
        # Tree models (Random Forest)
        importances = clf.feature_importances_
        top_indices = np.argsort(importances)[-10:]
        for i in top_indices:
            global_feats.append({"word": feature_names[i], "score": float(importances[i])})
            
    elif hasattr(clf, 'feature_log_prob_'):
        # Naive Bayes
        diff = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        top_indices = np.argsort(abs(diff))[-10:]
        for i in top_indices:
            global_feats.append({"word": feature_names[i], "score": float(diff[i])})
            
    # Local importance (simple LIME-like approach using coefficients/weights on specific input)
    local_feats = []
    if 'last_pred_text' in store:
        text = store['last_pred_text']
        tfidf = vect.transform([text])
        indices = tfidf.tocoo().col
        
        if hasattr(clf, 'coef_'):
            coefs = clf.coef_[0]
            for i in indices:
                local_feats.append({"word": feature_names[i], "score": float(coefs[i])})
    
    # Sort for chart
    local_feats.sort(key=lambda x: abs(x['score']), reverse=True)
    
    return jsonify({
        "global_features": global_feats,
        "local_features": local_feats[:10]
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)