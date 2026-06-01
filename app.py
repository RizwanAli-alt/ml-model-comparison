import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import time
import io
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Model Arena | ML Comparison Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced Custom CSS for Premium Design
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Rajdhani:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');
    
    /* Root variables for theming */
    :root {
        --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        --dark-bg: #0a0a0f;
        --card-bg: rgba(20, 20, 35, 0.8);
        --accent-cyan: #00f5ff;
        --accent-purple: #a855f7;
        --accent-pink: #ec4899;
        --accent-green: #22c55e;
        --text-primary: #ffffff;
        --text-secondary: #a1a1aa;
    }
    
    /* Main container styling */
    .stApp {
        background: linear-gradient(180deg, #0a0a0f 0%, #1a1a2e 50%, #0a0a0f 100%);
    }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        font-family: 'Orbitron', monospace;
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f5ff 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        padding: 2rem 0 0.5rem 0;
        letter-spacing: 3px;
        text-transform: uppercase;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 20px rgba(0, 245, 255, 0.3)); }
        to { filter: drop-shadow(0 0 30px rgba(168, 85, 247, 0.5)); }
    }
    
    .sub-header {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.3rem;
        color: #a1a1aa;
        text-align: center;
        margin-bottom: 2rem;
        letter-spacing: 2px;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, rgba(30, 30, 50, 0.9) 0%, rgba(20, 20, 35, 0.95) 100%);
        border: 1px solid rgba(168, 85, 247, 0.3);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #00f5ff, #a855f7, #ec4899);
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: rgba(0, 245, 255, 0.5);
        box-shadow: 0 12px 40px rgba(0, 245, 255, 0.15);
    }
    
    .metric-value {
        font-family: 'Orbitron', monospace;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00f5ff 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1rem;
        color: #a1a1aa;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    /* Model cards */
    .model-card {
        background: linear-gradient(145deg, rgba(30, 30, 50, 0.95) 0%, rgba(15, 15, 25, 0.98) 100%);
        border: 1px solid rgba(168, 85, 247, 0.2);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        position: relative;
        overflow: hidden;
    }
    
    .model-card::after {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(168, 85, 247, 0.03) 0%, transparent 70%);
        animation: rotate 20s linear infinite;
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    .model-title {
        font-family: 'Orbitron', monospace;
        font-size: 1.5rem;
        font-weight: 600;
        color: #00f5ff;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    /* Buttons */
    .stButton > button {
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        font-size: 1.1rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.8) 0%, rgba(236, 72, 153, 0.8) 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(168, 85, 247, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(168, 85, 247, 0.5);
        background: linear-gradient(135deg, rgba(168, 85, 247, 1) 0%, rgba(236, 72, 153, 1) 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid rgba(168, 85, 247, 0.2);
    }
    
    [data-testid="stSidebar"] .stMarkdown h2 {
        font-family: 'Orbitron', monospace;
        color: #00f5ff;
        font-size: 1.2rem;
        letter-spacing: 2px;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        background: rgba(30, 30, 50, 0.8);
        border-radius: 10px;
        color: #a1a1aa;
        border: 1px solid rgba(168, 85, 247, 0.2);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.3) 0%, rgba(236, 72, 153, 0.3) 100%);
        color: #00f5ff;
        border-color: rgba(0, 245, 255, 0.5);
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00f5ff 0%, #a855f7 50%, #ec4899 100%);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        font-family: 'Rajdhani', sans-serif;
        background: rgba(30, 30, 50, 0.6);
        border-radius: 10px;
        color: #00f5ff;
    }
    
    /* Dataframe styling */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Winner badge */
    .winner-badge {
        background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%);
        color: #1a1a2e;
        font-family: 'Orbitron', monospace;
        font-weight: 700;
        padding: 1rem 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.2rem;
        box-shadow: 0 4px 20px rgba(251, 191, 36, 0.4);
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { box-shadow: 0 4px 20px rgba(251, 191, 36, 0.4); }
        50% { box-shadow: 0 4px 40px rgba(251, 191, 36, 0.7); }
    }
    
    /* Feature tags */
    .feature-tag {
        display: inline-block;
        background: rgba(0, 245, 255, 0.1);
        border: 1px solid rgba(0, 245, 255, 0.3);
        color: #00f5ff;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        margin: 0.2rem;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(145deg, rgba(0, 245, 255, 0.05) 0%, rgba(168, 85, 247, 0.05) 100%);
        border-left: 4px solid #00f5ff;
        padding: 1rem 1.5rem;
        border-radius: 0 12px 12px 0;
        margin: 1rem 0;
    }
    
    /* Stats grid */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    
    /* Divider */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, rgba(168, 85, 247, 0.5) 50%, transparent 100%);
        margin: 2rem 0;
    }
    
    /* Hide metric default styling */
    div[data-testid="metric-container"] {
        background: transparent !important;
        border: none !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'results' not in st.session_state:
    st.session_state.results = {}
if 'training_history' not in st.session_state:
    st.session_state.training_history = {}

# Header
st.markdown('<h1 class="main-header">🧠 AI Model Arena</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced Machine Learning Model Comparison Platform</p>', unsafe_allow_html=True)

# Assignment info banner
st.markdown("""
<div class="info-box">
    <span style="font-family: 'Orbitron', monospace; color: #a855f7;">📌 Project</span><br>
    <span style="color: #e2e8f0;">AI Model Arena — Portfolio project: train and compare multiple ML models with visualizations and comprehensive metrics</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.markdown("## ⚙️ CONFIGURATION")
    st.markdown("---")
    
    # Dataset selection with icons
    st.markdown("### 📊 Dataset Selection")
    dataset_option = st.selectbox(
        "Choose Dataset",
        ["🌸 Iris Dataset", "🍷 Wine Dataset", "🏥 Breast Cancer Dataset", 
         "🔢 Digits Dataset", "📁 Upload Custom Dataset"],
        help="Select a standard dataset or upload your own"
    )
    
    st.markdown("---")
    
    # Model selection with descriptions
    st.markdown("### 🤖 Model Selection")
    st.markdown("*Select models to compare*")
    
    # Traditional ML Models
    st.markdown("**Traditional ML:**")
    use_logistic = st.checkbox("Logistic Regression", value=True, help="Linear classifier with probabilistic output")
    use_random_forest = st.checkbox("Random Forest", value=True, help="Ensemble of decision trees")
    use_svm = st.checkbox("Support Vector Machine", value=False, help="Finds optimal hyperplane")
    use_knn = st.checkbox("K-Nearest Neighbors", value=False, help="Instance-based learning")
    use_gradient_boost = st.checkbox("Gradient Boosting", value=False, help="Sequential ensemble method")
    
    # Deep Learning Models
    st.markdown("**Deep Learning:**")
    use_neural_network = st.checkbox("Deep Neural Network", value=True, help="Multi-layer perceptron with advanced architecture")
    use_advanced_nn = st.checkbox("Advanced DNN (Residual)", value=False, help="Neural network with skip connections")
    
    st.markdown("---")
    
    # Advanced Hyperparameters
    st.markdown("### 🎛️ Hyperparameters")
    
    with st.expander("📐 Data Split Settings"):
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random State", 0, 100, 42)
        use_cross_validation = st.checkbox("Use Cross-Validation", value=True)
        cv_folds = st.slider("CV Folds", 3, 10, 5) if use_cross_validation else 5
    
    with st.expander("🌲 Random Forest Settings"):
        n_estimators = st.slider("Number of Trees", 50, 300, 100, 25)
        max_depth_rf = st.slider("Max Depth", 3, 20, 10)
        min_samples_split = st.slider("Min Samples Split", 2, 10, 2)
    
    with st.expander("🧠 Neural Network Settings"):
        epochs = st.slider("Epochs", 20, 300, 100, 10)
        batch_size = st.slider("Batch Size", 8, 128, 32, 8)
        learning_rate = st.select_slider("Learning Rate", 
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.001)
        use_early_stopping = st.checkbox("Early Stopping", value=True)
        dropout_rate = st.slider("Dropout Rate", 0.1, 0.5, 0.3, 0.05)
    
    st.markdown("---")
    
    # Feature Engineering Options
    st.markdown("### 🔧 Advanced Options")
    with st.expander("Feature Engineering"):
        apply_pca = st.checkbox("Apply PCA", value=False)
        n_components = st.slider("PCA Components", 2, 10, 5) if apply_pca else 5
        scaler_type = st.selectbox("Scaler", ["StandardScaler", "MinMaxScaler", "None"])

# Helper Functions
def load_data(dataset_option, uploaded_file=None):
    """Load dataset based on user selection"""
    if "Iris" in dataset_option:
        from sklearn.datasets import load_iris
        data = load_iris()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, data.target_names, "Iris Dataset"
    
    elif "Wine" in dataset_option:
        from sklearn.datasets import load_wine
        data = load_wine()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, data.target_names, "Wine Dataset"
    
    elif "Breast Cancer" in dataset_option:
        from sklearn.datasets import load_breast_cancer
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, data.target_names, "Breast Cancer Dataset"
    
    elif "Digits" in dataset_option:
        from sklearn.datasets import load_digits
        data = load_digits()
        df = pd.DataFrame(data.data, columns=[f'pixel_{i}' for i in range(64)])
        df['target'] = data.target
        return df, [str(i) for i in range(10)], "Digits Dataset"
    
    elif "Upload" in dataset_option and uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        return df, None, "Custom Dataset"
    
    return None, None, None

def preprocess_data(df, test_size, random_state, scaler_type, apply_pca=False, n_components=5):
    """Enhanced preprocessing with multiple options"""
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    if scaler_type == "StandardScaler":
        scaler = StandardScaler()
    elif scaler_type == "MinMaxScaler":
        scaler = MinMaxScaler()
    else:
        scaler = None
    
    if scaler:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train.values
        X_test_scaled = X_test.values
    
    # Apply PCA if selected
    if apply_pca:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(n_components, X_train_scaled.shape[1]))
        X_train_scaled = pca.fit_transform(X_train_scaled)
        X_test_scaled = pca.transform(X_test_scaled)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()

def train_logistic_regression(X_train, X_test, y_train, y_test, cv_folds=5):
    """Train Logistic Regression with cross-validation"""
    start_time = time.time()
    
    model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, cv_scores

def train_random_forest(X_train, X_test, y_train, y_test, n_estimators, max_depth, min_samples_split, cv_folds=5):
    """Train Random Forest with enhanced parameters"""
    start_time = time.time()
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42,
        n_jobs=-1
    )
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, cv_scores

def train_svm(X_train, X_test, y_train, y_test, cv_folds=5):
    """Train Support Vector Machine"""
    start_time = time.time()
    
    model = SVC(kernel='rbf', probability=True, random_state=42)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, cv_scores

def train_knn(X_train, X_test, y_train, y_test, cv_folds=5):
    """Train K-Nearest Neighbors"""
    start_time = time.time()
    
    model = KNeighborsClassifier(n_neighbors=5, weights='distance')
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, cv_scores

def train_gradient_boosting(X_train, X_test, y_train, y_test, cv_folds=5):
    """Train Gradient Boosting Classifier"""
    start_time = time.time()
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, cv_scores

def train_neural_network(X_train, X_test, y_train, y_test, epochs, batch_size, 
                        learning_rate, dropout_rate, use_early_stopping):
    """Train Deep Neural Network with advanced architecture"""
    start_time = time.time()
    
    n_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    
    # Build advanced model
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,), kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(dropout_rate * 0.7),
        
        Dense(32, activation='relu'),
        Dropout(dropout_rate * 0.5),
        
        Dense(n_classes, activation='softmax' if n_classes > 2 else 'sigmoid')
    ])
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    if n_classes > 2:
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    else:
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    # Callbacks
    callbacks = []
    if use_early_stopping:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True))
        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6))
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=0
    )
    
    # Predict
    y_pred_proba = model.predict(X_test, verbose=0)
    if n_classes > 2:
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_pred_proba = np.column_stack([1-y_pred_proba.flatten(), y_pred_proba.flatten()])
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, history

def train_advanced_nn(X_train, X_test, y_train, y_test, epochs, batch_size, 
                     learning_rate, dropout_rate, use_early_stopping):
    """Train Advanced Neural Network with residual-like connections"""
    start_time = time.time()
    
    n_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    
    # Functional API for skip connections
    inputs = keras.Input(shape=(input_dim,))
    
    # First block
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(inputs)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    
    # Second block with residual
    x1 = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
    x1 = BatchNormalization()(x1)
    x1 = Dropout(dropout_rate)(x1)
    
    x2 = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x1)
    x2 = BatchNormalization()(x2)
    x2 = keras.layers.Add()([x1, x2])  # Skip connection
    x2 = Dropout(dropout_rate)(x2)
    
    # Third block
    x3 = Dense(64, activation='relu')(x2)
    x3 = Dropout(dropout_rate * 0.5)(x3)
    
    # Output
    outputs = Dense(n_classes, activation='softmax' if n_classes > 2 else 'sigmoid')(x3)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    if n_classes > 2:
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    else:
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    callbacks = []
    if use_early_stopping:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True))
        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6))
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=0
    )
    
    y_pred_proba = model.predict(X_test, verbose=0)
    if n_classes > 2:
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_pred_proba = np.column_stack([1-y_pred_proba.flatten(), y_pred_proba.flatten()])
    
    training_time = time.time() - start_time
    
    return model, y_pred, y_pred_proba, training_time, history

def calculate_metrics(y_test, y_pred, y_pred_proba):
    """Calculate comprehensive performance metrics"""
    accuracy = accuracy_score(y_test, y_pred)
    
    n_classes = len(np.unique(y_test))
    average = 'binary' if n_classes == 2 else 'weighted'
    
    precision = precision_score(y_test, y_pred, average=average, zero_division=0)
    recall = recall_score(y_test, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=average, zero_division=0)
    
    # Per-class metrics
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'classification_report': report
    }

def plot_confusion_matrix_plotly(y_test, y_pred, title, target_names=None):
    """Create interactive confusion matrix using Plotly"""
    cm = confusion_matrix(y_test, y_pred)
    
    labels = target_names if target_names is not None else [f'Class {i}' for i in range(len(cm))]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Purples',
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16, "color": "white"},
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color='#00f5ff')),
        xaxis_title="Predicted",
        yaxis_title="Actual",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#a1a1aa'),
        height=400
    )
    
    return fig

def plot_roc_curves(results, y_test):
    """Plot ROC curves for all models"""
    n_classes = len(np.unique(y_test))
    
    fig = go.Figure()
    
    colors = ['#00f5ff', '#a855f7', '#ec4899', '#22c55e', '#f59e0b', '#ef4444', '#3b82f6']
    
    for idx, (model_name, result) in enumerate(results.items()):
        y_pred_proba = result['y_pred_proba']
        
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f'{model_name} (AUC = {roc_auc:.3f})',
                mode='lines',
                line=dict(color=colors[idx % len(colors)], width=2)
            ))
    
    # Diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name='Random Classifier',
        mode='lines',
        line=dict(color='#4a4a5a', dash='dash', width=1)
    ))
    
    fig.update_layout(
        title=dict(text='ROC Curves Comparison', font=dict(size=18, color='#00f5ff')),
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,35,0.5)',
        font=dict(color='#a1a1aa'),
        legend=dict(x=0.6, y=0.1, bgcolor='rgba(0,0,0,0.5)'),
        height=500
    )
    
    return fig

def plot_metrics_radar(results):
    """Create radar chart comparing model metrics"""
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig = go.Figure()
    
    colors = ['#00f5ff', '#a855f7', '#ec4899', '#22c55e', '#f59e0b', '#ef4444', '#3b82f6']
    
    for idx, (model_name, result) in enumerate(results.items()):
        values = [result['metrics'][m] for m in metrics]
        values.append(values[0])  # Close the polygon
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics + [metrics[0]],
            name=model_name,
            fill='toself',
            fillcolor=f'rgba({int(colors[idx % len(colors)][1:3], 16)}, {int(colors[idx % len(colors)][3:5], 16)}, {int(colors[idx % len(colors)][5:7], 16)}, 0.2)',
            line=dict(color=colors[idx % len(colors)], width=2)
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor='rgba(168, 85, 247, 0.2)'),
            angularaxis=dict(gridcolor='rgba(168, 85, 247, 0.2)')
        ),
        title=dict(text='Model Performance Radar', font=dict(size=18, color='#00f5ff')),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#a1a1aa'),
        legend=dict(bgcolor='rgba(0,0,0,0.5)'),
        height=500
    )
    
    return fig

def plot_training_history(history, model_name):
    """Plot training history for neural networks"""
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Accuracy', 'Loss'))
    
    epochs = list(range(1, len(history.history['accuracy']) + 1))
    
    # Accuracy
    fig.add_trace(go.Scatter(x=epochs, y=history.history['accuracy'], 
                            name='Train Accuracy', mode='lines',
                            line=dict(color='#00f5ff', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history.history['val_accuracy'], 
                            name='Val Accuracy', mode='lines',
                            line=dict(color='#a855f7', width=2, dash='dash')), row=1, col=1)
    
    # Loss
    fig.add_trace(go.Scatter(x=epochs, y=history.history['loss'], 
                            name='Train Loss', mode='lines',
                            line=dict(color='#ec4899', width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=history.history['val_loss'], 
                            name='Val Loss', mode='lines',
                            line=dict(color='#22c55e', width=2, dash='dash')), row=1, col=2)
    
    fig.update_layout(
        title=dict(text=f'{model_name} - Training History', font=dict(size=18, color='#00f5ff')),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,35,0.5)',
        font=dict(color='#a1a1aa'),
        height=400,
        showlegend=True
    )
    
    return fig

def plot_feature_importance(model, feature_names, model_name):
    """Plot feature importance for tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        fig = go.Figure(go.Bar(
            x=importances[indices],
            y=[feature_names[i] if i < len(feature_names) else f'Feature {i}' for i in indices],
            orientation='h',
            marker=dict(
                color=importances[indices],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='Importance')
            )
        ))
        
        fig.update_layout(
            title=dict(text=f'{model_name} - Feature Importance', font=dict(size=18, color='#00f5ff')),
            xaxis_title='Importance',
            yaxis_title='Feature',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(20,20,35,0.5)',
            font=dict(color='#a1a1aa'),
            height=500,
            yaxis=dict(autorange='reversed')
        )
        
        return fig
    return None

def plot_comprehensive_comparison(results):
    """Create comprehensive comparison bar chart"""
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig = go.Figure()
    
    colors = ['#00f5ff', '#a855f7', '#ec4899', '#22c55e']
    
    x_positions = np.arange(len(models))
    bar_width = 0.2
    
    for i, metric in enumerate(metrics):
        values = [results[model]['metrics'][metric] for model in models]
        fig.add_trace(go.Bar(
            name=metric.replace('_', ' ').title(),
            x=[x + (i - 1.5) * bar_width for x in x_positions],
            y=values,
            marker_color=colors[i],
            width=bar_width,
            text=[f'{v:.3f}' for v in values],
            textposition='outside',
            textfont=dict(size=10)
        ))
    
    fig.update_layout(
        title=dict(text='Comprehensive Model Comparison', font=dict(size=20, color='#00f5ff')),
        xaxis=dict(
            tickmode='array',
            tickvals=list(x_positions),
            ticktext=models,
            title='Model'
        ),
        yaxis=dict(title='Score', range=[0, 1.15]),
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,35,0.5)',
        font=dict(color='#a1a1aa'),
        legend=dict(x=0.8, y=0.95, bgcolor='rgba(0,0,0,0.5)'),
        height=500
    )
    
    return fig

# File uploader for custom dataset
uploaded_file = None
if "Upload" in dataset_option:
    st.markdown("### 📁 Upload Your Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV file (must have 'target' column)",
        type=['csv'],
        help="Your CSV must contain a column named 'target' for classification labels"
    )

# Main action buttons
col1, col2, col3, col4 = st.columns(4)

with col1:
    load_btn = st.button("📊 Load Dataset", use_container_width=True)
    
with col2:
    train_btn = st.button("🚀 Train Models", use_container_width=True)
    
with col3:
    compare_btn = st.button("📈 Compare Results", use_container_width=True)

with col4:
    export_btn = st.button("💾 Export Report", use_container_width=True)

# Load Data
if load_btn:
    df, target_names, dataset_name = load_data(dataset_option, uploaded_file)
    
    if df is not None:
        st.session_state.df = df
        st.session_state.target_names = target_names
        st.session_state.dataset_name = dataset_name
        st.success(f"✅ **{dataset_name}** loaded successfully!")
    else:
        st.error("❌ Please upload a CSV file for custom dataset")

# Display dataset information
if 'df' in st.session_state:
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📊 Dataset Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Preview", "📈 Statistics", "📊 Distribution", "🔍 Correlation"])
    
    with tab1:
        st.dataframe(st.session_state.df.head(10), use_container_width=True)
        
        # Quick stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Samples</div>
                <div class="metric-value">{st.session_state.df.shape[0]}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Features</div>
                <div class="metric-value">{st.session_state.df.shape[1] - 1}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Classes</div>
                <div class="metric-value">{st.session_state.df['target'].nunique()}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Missing Values</div>
                <div class="metric-value">{st.session_state.df.isnull().sum().sum()}</div>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.dataframe(st.session_state.df.describe(), use_container_width=True)
    
    with tab3:
        # Interactive class distribution
        class_counts = st.session_state.df['target'].value_counts().reset_index()
        class_counts.columns = ['Class', 'Count']
        
        fig = px.bar(
            class_counts, x='Class', y='Count',
            color='Count',
            color_continuous_scale='Purples',
            title='Target Class Distribution'
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(20,20,35,0.5)',
            font=dict(color='#a1a1aa')
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        # Correlation heatmap
        numeric_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1 and len(numeric_cols) <= 20:
            corr = st.session_state.df[numeric_cols].corr()
            
            fig = px.imshow(
                corr,
                color_continuous_scale='RdBu_r',
                aspect='auto',
                title='Feature Correlation Matrix'
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#a1a1aa'),
                height=600
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Correlation matrix is shown for datasets with 2-20 numeric features")

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Train models
if train_btn and 'df' in st.session_state:
    selected_models = []
    if use_logistic:
        selected_models.append('Logistic Regression')
    if use_random_forest:
        selected_models.append('Random Forest')
    if use_svm:
        selected_models.append('Support Vector Machine')
    if use_knn:
        selected_models.append('K-Nearest Neighbors')
    if use_gradient_boost:
        selected_models.append('Gradient Boosting')
    if use_neural_network:
        selected_models.append('Deep Neural Network')
    if use_advanced_nn:
        selected_models.append('Advanced DNN')
    
    if len(selected_models) < 1:
        st.error("❌ Please select at least one model to train!")
    else:
        with st.spinner("🔄 Training models... This may take a moment"):
            
            # Preprocess data
            X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(
                st.session_state.df, test_size, random_state, scaler_type, apply_pca, n_components
            )
            
            st.session_state.results = {}
            st.session_state.training_history = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_models = len(selected_models)
            completed = 0
            
            # Train each selected model
            for model_name in selected_models:
                status_text.text(f"🔄 Training {model_name}...")
                
                try:
                    if model_name == 'Logistic Regression':
                        model, y_pred, y_pred_proba, train_time, cv_scores = train_logistic_regression(
                            X_train, X_test, y_train, y_test, cv_folds)
                        
                    elif model_name == 'Random Forest':
                        model, y_pred, y_pred_proba, train_time, cv_scores = train_random_forest(
                            X_train, X_test, y_train, y_test, n_estimators, max_depth_rf, 
                            min_samples_split, cv_folds)
                        
                    elif model_name == 'Support Vector Machine':
                        model, y_pred, y_pred_proba, train_time, cv_scores = train_svm(
                            X_train, X_test, y_train, y_test, cv_folds)
                        
                    elif model_name == 'K-Nearest Neighbors':
                        model, y_pred, y_pred_proba, train_time, cv_scores = train_knn(
                            X_train, X_test, y_train, y_test, cv_folds)
                        
                    elif model_name == 'Gradient Boosting':
                        model, y_pred, y_pred_proba, train_time, cv_scores = train_gradient_boosting(
                            X_train, X_test, y_train, y_test, cv_folds)
                        
                    elif model_name == 'Deep Neural Network':
                        model, y_pred, y_pred_proba, train_time, history = train_neural_network(
                            X_train, X_test, y_train, y_test, epochs, batch_size,
                            learning_rate, dropout_rate, use_early_stopping)
                        cv_scores = np.array([0])  # DL doesn't use CV in same way
                        st.session_state.training_history[model_name] = history
                        
                    elif model_name == 'Advanced DNN':
                        model, y_pred, y_pred_proba, train_time, history = train_advanced_nn(
                            X_train, X_test, y_train, y_test, epochs, batch_size,
                            learning_rate, dropout_rate, use_early_stopping)
                        cv_scores = np.array([0])
                        st.session_state.training_history[model_name] = history
                    
                    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
                    
                    st.session_state.results[model_name] = {
                        'model': model,
                        'y_pred': y_pred,
                        'y_pred_proba': y_pred_proba,
                        'metrics': metrics,
                        'training_time': train_time,
                        'cv_scores': cv_scores
                    }
                    
                except Exception as e:
                    st.warning(f"⚠️ Error training {model_name}: {str(e)}")
                
                completed += 1
                progress_bar.progress(completed / total_models)
            
            st.session_state.y_test = y_test
            st.session_state.feature_names = feature_names
            st.session_state.models_trained = True
            
            status_text.empty()
            progress_bar.empty()
            st.success(f"✅ Successfully trained {completed} models!")
            st.rerun()

# Display Results
if st.session_state.models_trained and 'results' in st.session_state and len(st.session_state.results) > 0:
    
    st.markdown("### 🎯 Model Performance Results")
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Find best model
    best_model_name = max(st.session_state.results.items(), 
                         key=lambda x: x[1]['metrics']['accuracy'])[0]
    
    # Winner announcement
    st.markdown(f"""
    <div class="winner-badge">
        🏆 BEST PERFORMING MODEL: {best_model_name.upper()} 
        (Accuracy: {st.session_state.results[best_model_name]['metrics']['accuracy']:.4f})
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Individual model results
    for model_name, result in st.session_state.results.items():
        is_winner = model_name == best_model_name
        icon = "🏆" if is_winner else "📌"
        
        st.markdown(f"""
        <div class="model-card" style="{'border-color: rgba(251, 191, 36, 0.5);' if is_winner else ''}">
            <div class="model-title">{icon} {model_name} {'(WINNER)' if is_winner else ''}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Metrics display
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">{result['metrics']['accuracy']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">{result['metrics']['precision']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Recall</div>
                <div class="metric-value">{result['metrics']['recall']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">F1 Score</div>
                <div class="metric-value">{result['metrics']['f1_score']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Train Time</div>
                <div class="metric-value" style="font-size: 1.5rem;">{result['training_time']:.2f}s</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Cross-validation score (if applicable)
        if result['cv_scores'].mean() > 0:
            st.markdown(f"""
            <div class="info-box">
                <span style="color: #00f5ff;">📊 Cross-Validation:</span> 
                Mean Accuracy: {result['cv_scores'].mean():.4f} (±{result['cv_scores'].std():.4f})
            </div>
            """, unsafe_allow_html=True)
        
        # Expandable sections
        with st.expander(f"🔍 View {model_name} Details"):
            tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Additional Info"])
            
            with tab1:
                fig = plot_confusion_matrix_plotly(
                    st.session_state.y_test, 
                    result['y_pred'],
                    f"{model_name} - Confusion Matrix",
                    st.session_state.target_names
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                report_df = pd.DataFrame(result['metrics']['classification_report']).transpose()
                st.dataframe(report_df.style.format('{:.4f}'), use_container_width=True)
            
            with tab3:
                # Training history for neural networks
                if model_name in st.session_state.training_history:
                    fig = plot_training_history(st.session_state.training_history[model_name], model_name)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Feature importance for tree-based models
                if hasattr(result['model'], 'feature_importances_'):
                    fig = plot_feature_importance(result['model'], st.session_state.feature_names, model_name)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("<br>", unsafe_allow_html=True)

# Compare Results
if compare_btn and st.session_state.models_trained:
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📊 Comprehensive Model Comparison")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Bar Chart", "🎯 Radar Chart", "📈 ROC Curves", "📋 Summary Table"])
    
    with tab1:
        fig = plot_comprehensive_comparison(st.session_state.results)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = plot_metrics_radar(st.session_state.results)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        n_classes = len(np.unique(st.session_state.y_test))
        if n_classes == 2:
            fig = plot_roc_curves(st.session_state.results, st.session_state.y_test)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("ROC curves are displayed for binary classification problems. For multi-class, see individual model results.")
    
    with tab4:
        comparison_data = []
        for model_name, result in st.session_state.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': f"{result['metrics']['accuracy']:.4f}",
                'Precision': f"{result['metrics']['precision']:.4f}",
                'Recall': f"{result['metrics']['recall']:.4f}",
                'F1 Score': f"{result['metrics']['f1_score']:.4f}",
                'Training Time (s)': f"{result['training_time']:.3f}",
                'CV Mean (if applicable)': f"{result['cv_scores'].mean():.4f}" if result['cv_scores'].mean() > 0 else "N/A"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)

# Export Report
if export_btn and st.session_state.models_trained:
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 💾 Export Results")
    
    # Create comprehensive report
    comparison_data = []
    for model_name, result in st.session_state.results.items():
        comparison_data.append({
            'Model': model_name,
            'Accuracy': result['metrics']['accuracy'],
            'Precision': result['metrics']['precision'],
            'Recall': result['metrics']['recall'],
            'F1 Score': result['metrics']['f1_score'],
            'Training Time (s)': result['training_time']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv = comparison_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV Report",
            data=csv,
            file_name="ml_model_comparison_results.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        # Create detailed text report
        report_text = f"""
========================================
ML MODEL COMPARISON REPORT
========================================
Dataset: {st.session_state.get('dataset_name', 'Unknown')}
Date: {time.strftime('%Y-%m-%d %H:%M:%S')}
========================================

MODELS COMPARED:
"""
        for model_name, result in st.session_state.results.items():
            report_text += f"""
{model_name}:
  - Accuracy:  {result['metrics']['accuracy']:.4f}
  - Precision: {result['metrics']['precision']:.4f}
  - Recall:    {result['metrics']['recall']:.4f}
  - F1 Score:  {result['metrics']['f1_score']:.4f}
  - Training Time: {result['training_time']:.3f}s
"""
        
        best_model = max(st.session_state.results.items(), 
                        key=lambda x: x[1]['metrics']['accuracy'])
        report_text += f"""
========================================
CONCLUSION
========================================
Best Performing Model: {best_model[0]}
Best Accuracy: {best_model[1]['metrics']['accuracy']:.4f}
========================================
"""
        
        st.download_button(
            label="📄 Download Text Report",
            data=report_text,
            file_name="ml_model_comparison_report.txt",
            mime="text/plain",
            use_container_width=True
        )

# Footer
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; padding: 2rem; color: #4a4a5a;">
    <p style="font-family: 'Orbitron', monospace; font-size: 1.2rem; color: #a855f7;">
        🧠 AI MODEL ARENA
    </p>
    <p style="font-family: 'Rajdhani', sans-serif; color: #6b7280;">
        Assignment #4 | Machine Learning Model Comparison Platform<br>
        Comparing Traditional ML & Deep Learning Models
    </p>
    <p style="font-family: 'Space Mono', monospace; font-size: 0.8rem; color: #4a4a5a; margin-top: 1rem;">
        Features: Cross-Validation • Interactive Visualizations • ROC Analysis • Feature Importance • Export Reports
    </p>
</div>
""", unsafe_allow_html=True)