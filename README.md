# AI Model Arena — ML Model Comparison Platform

A comprehensive Streamlit application for comparing multiple Machine Learning models on standard datasets.

## Features

- **Multiple ML Models**: Compare three different models:
  - Logistic Regression (Classical ML)
  - Random Forest (Ensemble Method)
  - Neural Network (Deep Learning - Multi-layer architecture)

- **Built-in Datasets**:
  - Iris Dataset
  - Wine Dataset
  - Breast Cancer Dataset
  - Custom CSV upload support

- **Comprehensive Analysis**:
  - Accuracy, Precision, Recall, F1 Score
  - Confusion Matrices
  - Training time comparison
  - Visual performance comparisons
  - Downloadable results

- **Efficient Design**:
  - Clean, intuitive interface
  - Real-time progress tracking
  - Interactive visualizations
  - Responsive layout

## Installation

1. Install Python (3.8 or higher)

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. The app will open in your default browser

3. Follow these steps:
   - **Select Dataset**: Choose from built-in datasets or upload your own CSV
   - **Configure Models**: Select which models to train and adjust hyperparameters
   - **Load Data**: Click "Load Data" to load your selected dataset
   - **Train Models**: Click "Train Models" to train all selected models
   - **Compare Results**: Click "Compare Results" to see detailed comparisons

## Live Demo

Try the live app here: [Live Demo — Streamlit app](https://ml-model-comparison.streamlit.app/)

## Custom Dataset Format

If uploading a custom CSV file, ensure it has:
- Feature columns (numeric values)
- A column named `target` containing class labels (0, 1, 2, etc.)

Example:
```csv
feature1,feature2,feature3,target
1.2,3.4,5.6,0
2.3,4.5,6.7,1
3.4,5.6,7.8,0
```

## Model Details

### 1. Logistic Regression
- Classical statistical model
- Fast training
- Good baseline performance
- Interpretable results

### 2. Random Forest
- Ensemble learning method
- Multiple decision trees
- Handles non-linear relationships
- Feature importance analysis

### 3. Neural Network (Deep Learning)
- Multi-layer architecture:
  - Input layer (adaptive to features)
  - Hidden layers: 128 → 64 → 32 neurons
  - Dropout layers (0.3, 0.3, 0.2) for regularization
  - Output layer with softmax/sigmoid activation
- Uses Adam optimizer
- Trained with validation split

## Performance Metrics

- **Accuracy**: Overall correctness of predictions
- **Precision**: Proportion of positive predictions that are correct
- **Recall**: Proportion of actual positives correctly identified
- **F1 Score**: Harmonic mean of precision and recall
- **Training Time**: Time taken to train the model

## Configuration Options

### Sidebar Settings:
- Dataset selection
- Model selection (enable/disable specific models)
- Test size (10-50%)
- Random state for reproducibility
- Random Forest: Number of trees
- Neural Network: Epochs and batch size

## Output

The app provides:
- Individual model performance metrics
- Confusion matrices for each model
- Comparative visualizations
- Best model recommendation
- Detailed metrics table
- Downloadable CSV results

## Project Requirements Met

- ✅ Applied three ML models on standard dataset
- ✅ At least one Deep Learning model (Neural Network)
- ✅ Results comparison with multiple metrics
- ✅ Group of 2-3 students support
- ✅ Clean, efficient design
- ✅ Professional documentation

## Tips for Best Results

1. **Start Simple**: Begin with built-in datasets to understand the workflow
2. **Tune Hyperparameters**: Adjust settings in sidebar for optimal performance
3. **Compare Multiple Runs**: Try different configurations to see variations
4. **Analyze Confusion Matrices**: Understand where models make mistakes
5. **Consider Training Time**: Balance accuracy with computational cost

## Troubleshooting

**Issue**: Models not training
- Solution: Ensure at least one model is selected in the sidebar

**Issue**: Custom dataset fails
- Solution: Verify CSV has 'target' column and numeric features

**Issue**: Slow training
- Solution: Reduce Neural Network epochs or Random Forest trees

## Project Structure

```
ML/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Technologies Used

- **Streamlit**: Web application framework
- **Scikit-learn**: ML algorithms and preprocessing
- **TensorFlow/Keras**: Deep Learning neural network
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualizations
- **NumPy**: Numerical operations

## Project Submission

For project submission or portfolio inclusion, include:
1. This entire project folder
2. Screenshots of results
3. Brief report on findings (which model performed best and why)

## License

This project was developed for educational purposes.

## Contact

For questions or issues, please contact your course instructor.

---

**AI Model Arena** | ML Model Comparison Platform | Machine Learning Course
