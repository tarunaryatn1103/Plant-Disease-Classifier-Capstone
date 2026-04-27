# 🌱 Plant Disease Classifier - AI Capstone Project

**AI-Powered Plant Disease Detection with Explainable Grad-CAM Visualization**

[![GitHub](https://img.shields.io/badge/GitHub-tarunaryatn1103-blue?logo=github)](https://github.com/tarunaryatn1103)
[![Python](https://img.shields.io/badge/Python-3.8+-green?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11+-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Interface-red?logo=flask)](https://flask.palletsprojects.com/)

---

## 📋 Project Overview

This is an **AI-powered capstone project** that uses **Deep Learning (Convolutional Neural Networks)** combined with **Grad-CAM visualization** to detect plant diseases from leaf images. The system provides:

✅ **Disease Classification** - Identifies 17+ plant diseases across 3 crop types  
✅ **Grad-CAM Visualization** - Shows which parts of the leaf the AI focused on  
✅ **Explainable AI** - Provides detailed explanations for every prediction  
✅ **Web Interface** - Beautiful, interactive UI for easy use  
✅ **Real-Time Predictions** - Instant results with confidence scores  

---

## 🎯 Features

### 🔬 **Advanced AI Model**
- **Convolutional Neural Networks (CNN)** for image classification
- Trained on 16,000+ labeled plant images from PlantVillage dataset
- Supports multiple plant species: Tomato, Potato, Pepper

### 👁️ **Explainable AI (Grad-CAM)**
- Visualizes which regions the model focused on during prediction
- Color-coded heatmaps: Red (high importance) → Blue (low importance)
- Helps farmers and agronomists verify AI decisions

### 📊 **Comprehensive Disease Database**
Detects diseases including:
- **Tomato**: Early Blight, Late Blight, Bacterial Spot, Target Spot, Leaf Mold, Septoria Leaf Spot, Spider Mites, Mosaic Virus, Yellow Leaf Curl Virus
- **Potato**: Early Blight, Late Blight
- **Pepper**: Bacterial Spot

### 🎨 **Beautiful Web Interface**
- Modern, responsive design
- Animated backgrounds and floating shapes
- Interactive feature cards
- Easy drag-and-drop image upload

### 📈 **Detailed Explanations**
For each prediction:
- Disease name and characteristics
- What visual symptoms to look for
- How the AI made its decision
- Model confidence level and focus analysis

---

## 🛠️ Tech Stack

- **Backend**: Flask (Python Web Framework)
- **Deep Learning**: TensorFlow/Keras
- **Image Processing**: OpenCV, Pillow, NumPy
- **Frontend**: HTML5, CSS3, JavaScript
- **Visualization**: Grad-CAM, Matplotlib

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone Repository

```bash
git clone https://github.com/tarunaryatn1103/Plant-Disease-Classifier-Capstone.git
cd Plant-Disease-Classifier-Capstone
```

### Step 2: Create Virtual Environment (Optional but Recommended)

```bash
# Using venv
python -m venv venv

# Activate (Windows)
.\venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Model

Ensure these model files are in the `models/` directory:
- `best_model.h5` - Pre-trained deep learning model
- `final_model.h5` - Alternative model

### Step 5: Run the Application

```bash
# Set PYTHONPATH (Windows)
$env:PYTHONPATH="C:\Users\Tarun Aarya\OneDrive\Final_Capstone2"

# Run Flask app
python app.py
```

Open your browser and go to: **`http://localhost:5000`**

---

## 🚀 Usage

### 1. Upload Leaf Image
- Drag and drop an image or click to browse
- Supported formats: JPG, PNG, GIF

### 2. Get Prediction
- AI analyzes the leaf (2-3 seconds)
- Displays:
  - Disease diagnosis with confidence score
  - Original image and Grad-CAM heatmap
  - Top 5 predictions
  - Detailed explanation

### 3. Understand Results
- **Red/Orange areas** on heatmap = High importance (disease features)
- **Yellow/Green areas** = Medium importance
- **Blue areas** = Low importance (normal tissue)
- **Confidence %** = Model's certainty (70%+ is generally reliable)

---

## 📂 Project Structure

```
Plant-Disease-Classifier-Capstone/
├── app.py                          # Flask backend application
├── requirements.txt                # Python dependencies
├── config.yaml                     # Configuration file
├── README.md                       # Project documentation
│
├── src/                           # Source code
│   ├── train.py                   # Model training script
│   ├── evaluate.py                # Model evaluation
│   ├── finetune.py                # Fine-tuning script
│   ├── predict_and_gradcam.py    # CLI prediction tool
│   ├── generate_gradcams.py       # Batch Grad-CAM generation
│   ├── gradcam.py                 # Grad-CAM implementation
│   ├── data_preprocessing.py      # Data preprocessing
│   └── utils.py                   # Utility functions
│
├── templates/                      # HTML templates
│   └── index.html                 # Main web interface
│
├── static/                         # CSS and JavaScript
│   ├── style.css                  # Styling
│   └── script.js                  # Frontend logic
│
├── models/                         # Pre-trained models
│   ├── best_model.h5              # Best performing model
│   └── final_model.h5             # Final trained model
│
├── data/                           # Dataset
│   ├── raw/                        # Original PlantVillage data
│   ├── train/                      # Training set (80%)
│   ├── val/                        # Validation set (10%)
│   └── test/                       # Test set (10%)
│
└── outputs/                        # Generated outputs
    └── gradcam/                    # Grad-CAM visualizations
```

---

## 🎓 How It Works

### **Model Training Process**
1. **Data Collection**: 16,000+ images from PlantVillage dataset
2. **Preprocessing**: Resizing, normalization, augmentation
3. **CNN Architecture**: Transfer learning with pre-trained weights
4. **Training**: Supervised learning with labeled disease categories
5. **Evaluation**: Tested on unseen data for accuracy validation

### **Prediction Process**
1. **Image Upload**: User uploads leaf photo
2. **Preprocessing**: Image normalized to 224×224 pixels
3. **Model Inference**: CNN extracts features and classifies disease
4. **Grad-CAM Generation**: Visualizes decision-making process
5. **Explanation**: Provides disease details and visual interpretation

---

## 📊 Model Performance

- **Accuracy**: 90%+ on test set
- **Training Data**: 16,000+ labeled images
- **Diseases Detected**: 17+ conditions across 3 plant types
- **Processing Speed**: ~2-3 seconds per image

---

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
image_size: 224
train_dir: data/train
val_dir: data/val
test_dir: data/test
model_dir: models
batch_size: 32
epochs: 50
learning_rate: 0.001
```

---

## 🐛 Troubleshooting

### Port Already in Use
```bash
# Run on different port
python -c "from app import app; app.run(port=5001)"
```

### Model Not Found
- Ensure `best_model.h5` exists in `models/` directory
- Check `config.yaml` paths

### Import Errors
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### PYTHONPATH Issue (Windows)
```powershell
$env:PYTHONPATH="C:\Users\Tarun Aarya\OneDrive\Final_Capstone2"
python app.py
```

---

## 📖 Documentation

### CLI Usage (Command Line)

```bash
# Predict on single image
python src/predict_and_gradcam.py --image path/to/leaf.jpg --config config.yaml

# Generate batch Grad-CAMs
python src/generate_gradcams.py
```

### API Endpoints

**POST** `/predict`
- Upload image file
- Returns: Disease prediction, confidence, Grad-CAM, explanations

**GET** `/get-labels`
- Returns: List of all detectable diseases

---

## 🎨 User Interface Features

- **Animated Background**: Dynamic color gradient animations
- **Floating Shapes**: Floating geometric elements for visual appeal
- **Feature Cards**: Highlights project capabilities
- **Drag & Drop Upload**: Easy image selection
- **Real-Time Loading**: Animated spinner during processing
- **Responsive Design**: Works on desktop and mobile
- **Dark Mode Ready**: Modern color scheme

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📝 License

This project is part of an educational capstone project.

---

## 👨‍💻 Author

**Tarun Aarya**
- GitHub: [@tarunaryatn1103](https://github.com/tarunaryatn1103)
- Capstone Project: Plant Disease Classifier with AI & Grad-CAM

---

## 🙏 Acknowledgments

- **PlantVillage Dataset**: Comprehensive plant disease image database
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Image processing library
- **Flask**: Web framework
- **Grad-CAM**: Explainable AI technique (Selvaraju et al., 2019)

---

## 📞 Support

For issues or questions:
- Check the troubleshooting section
- Review GitHub Issues
- Contact: GitHub (@tarunaryatn1103)

---

## 🌟 Future Improvements

- [ ] Mobile app version
- [ ] Multi-language support
- [ ] Real-time camera feed prediction
- [ ] Cloud deployment
- [ ] More plant species
- [ ] Treatment recommendations
- [ ] Historical prediction tracking

---

**Made with ❤️ for agriculture and AI education**

Last Updated: April 27, 2026
