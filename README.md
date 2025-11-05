# Brain Tumor Detection System

A deep learning system for detecting brain tumors in MRI images using Convolutional Neural Networks.

## Project Structure

```
Brain_Tumor_Detection/
│
├── data/
│   ├── raw/              # Raw MRI images
│   │   ├── yes/         # Images with tumor
│   │   └── no/          # Images without tumor
│   └── test_samples/    # Test images
│
├── models/              # Trained models
│   └── brain_tumor_model.h5
│
├── notebooks/          # Jupyter notebooks
│   └── exploration.ipynb
│
├── src/               # Source code
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── visualize_results.py
│   └── utils.py
│
├── app/               # Web application
│   ├── app.py
│   └── static/
│       ├── styles.css
│       └── logo.png
│
├── results/           # Output files
│   ├── accuracy_plot.png
│   └── confusion_matrix.png
│
├── docs/             # Documentation
│   ├── project_report.pdf
│   └── presentation.pptx
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup and Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection
```

2. Create a virtual environment and activate it:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

1. Place your MRI images in the appropriate folders:
   - `dataset/yes/` for images with tumors
   - `dataset/no/` for images without tumors

2. Run the training script:
```bash
python src/train_model.py
```

### Testing Individual Images

To test the model with a single image:
```bash
python src/test_model.py
```

### Running the Web Application

Start the Streamlit application:
```bash
streamlit run app/app.py
```

## Model Architecture

The CNN model architecture consists of:
- Multiple convolutional layers with ReLU activation
- MaxPooling layers for feature extraction
- Dense layers for classification
- Dropout for regularization

## Results

The model's performance metrics and visualizations can be found in the `results/` directory:
- Accuracy plots showing training and validation accuracy
- Confusion matrix for model evaluation

## Dependencies

Main dependencies include:
- TensorFlow
- Keras
- Streamlit
- NumPy
- Matplotlib
- Scikit-learn

See `requirements.txt` for a complete list.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.