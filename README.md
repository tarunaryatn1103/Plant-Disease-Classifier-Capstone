# 🌱 Plant Disease Classifier - Web Interface

Beautiful web-based frontend for plant disease classification with Grad-CAM visualization!

## Features

✨ **Drag & Drop Upload** - Simply drag leaf images or click to upload  
🎯 **Real-time Prediction** - Get instant disease classification with confidence scores  
🔥 **Grad-CAM Visualization** - See which parts of the leaf the AI focused on  
📊 **Top 5 Predictions** - View all predictions with confidence percentages  
📱 **Responsive Design** - Works on desktop and mobile devices  

## Setup

### 1. Install Flask (if not already installed)

```powershell
pip install Flask Werkzeug
```

Or install all dependencies:

```powershell
pip install -r requirements.txt
```

### 2. Run the Web Server

From your project directory `C:\Users\Tarun Aarya\OneDrive\Final_Capstone2`:

```powershell
cd C:\Users\Tarun Aarya\OneDrive\Final_Capstone2
$env:PYTHONPATH="C:\Users\Tarun Aarya\OneDrive\Final_Capstone2"
python app.py
```

### 3. Open in Browser

Once you see `Running on http://127.0.0.1:5000`, open your browser and go to:

```
http://localhost:5000
```

## How to Use

1. **Upload Image** - Drag & drop a leaf image or click to browse
2. **Wait for Processing** - The AI will analyze the image (takes ~2-3 seconds)
3. **View Results** - See:
   - Original leaf image
   - Grad-CAM heatmap showing AI focus areas
   - Disease prediction with confidence percentage
   - Top 5 possible predictions
4. **Upload Another** - Click "Upload Another" to test more images

## Understanding the Results

- **Red areas in Grad-CAM**: High importance regions used by the model
- **Confidence Score**: Percentage certainty of the prediction
- **Top Predictions**: Alternative predictions ranked by confidence

## File Structure

```
Final_Capstone2/
├── app.py                    # Flask backend
├── templates/
│   └── index.html           # Web interface
├── static/
│   ├── style.css            # Styling
│   └── script.js            # Frontend logic
├── uploads/                 # Uploaded images (auto-created)
└── outputs/gradcam/single/  # Generated Grad-CAM images
```

## Troubleshooting

**Port already in use?**
```powershell
# Run on a different port
python -c "from app import app; app.run(port=5001)"
```

**Image not uploading?**
- Check file format (JPG, PNG, GIF supported)
- File size should be < 16MB

**Model loading error?**
- Ensure `models/best_model.h5` exists
- Check `config.yaml` for correct paths

## Commands Quick Reference

```powershell
# Set Python path
$env:PYTHONPATH="C:\Users\Tarun Aarya\OneDrive\Final_Capstone2"

# Run Flask app
python app.py

# Install Flask
pip install Flask Werkzeug

# Test on different port
python -c "from app import app; app.run(port=5001)"
```

---

Enjoy predicting plant diseases! 🌿
