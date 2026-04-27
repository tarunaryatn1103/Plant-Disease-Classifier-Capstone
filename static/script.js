const uploadBox = document.getElementById('uploadBox');
const imageInput = document.getElementById('imageInput');
const loadingDiv = document.getElementById('loading');
const resultsDiv = document.getElementById('results');
const errorDiv = document.getElementById('error');

// Click to upload
uploadBox.addEventListener('click', () => imageInput.click());

// Drag and drop
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleImageUpload(files[0]);
    }
});

// File input change
imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleImageUpload(e.target.files[0]);
    }
});

function handleImageUpload(file) {
    // Validate file
    const validTypes = ['image/jpeg', 'image/png', 'image/gif', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
        showError('Invalid file type. Please upload an image (JPG, PNG, or GIF)');
        return;
    }

    if (file.size > 16 * 1024 * 1024) {
        showError('File is too large. Maximum size is 16MB');
        return;
    }

    // Show loading
    uploadBox.style.display = 'none';
    resultsDiv.style.display = 'none';
    errorDiv.style.display = 'none';
    loadingDiv.style.display = 'block';

    // Create FormData
    const formData = new FormData();
    formData.append('file', file);

    // Send to backend
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            return response.json().then(data => {
                throw new Error(data.error || 'Prediction failed');
            });
        }
        return response.json();
    })
    .then(data => {
        if (data.success) {
            displayResults(data);
        } else {
            throw new Error(data.error || 'Prediction failed');
        }
    })
    .catch(error => {
        console.error('Error:', error);
        showError(error.message || 'An error occurred during prediction');
    });
}

function displayResults(data) {
    // Hide loading
    loadingDiv.style.display = 'none';

    // Display images
    document.getElementById('uploadedImage').src = data.upload_image;
    document.getElementById('gradcamImage').src = data.gradcam_image;

    // Display disease name
    const diseaseName = document.getElementById('diseaseName');
    diseaseName.textContent = formatDiseaseLabel(data.predicted_label);

    // Display confidence
    const confidencePercentage = document.getElementById('confidencePercentage');
    confidencePercentage.textContent = data.confidence_percentage + '%';

    const confidenceBar = document.getElementById('confidenceBar');
    const confidenceValue = (data.confidence_percentage / 100) * 100;
    confidenceBar.style.width = confidenceValue + '%';
    confidenceBar.textContent = data.confidence_percentage + '%';

    // Display top predictions
    const predictionsList = document.getElementById('predictionsList');
    predictionsList.innerHTML = '';
    data.all_predictions.forEach((pred, index) => {
        const item = document.createElement('div');
        item.className = 'prediction-item';
        item.innerHTML = `
            <span class="prediction-item-label">${index + 1}. ${formatDiseaseLabel(pred.label)}</span>
            <span class="prediction-item-confidence">${(pred.confidence * 100).toFixed(2)}%</span>
        `;
        predictionsList.appendChild(item);
    });

    // Display interpretation
    if (data.interpretation) {
        const interp = data.interpretation;
        document.getElementById('explanationDiseaseType').textContent = interp.explanation.disease_name;
        document.getElementById('explanationDescription').textContent = interp.explanation.description;
        document.getElementById('explanationWhatAISaw').textContent = interp.explanation.what_ai_saw;
        document.getElementById('focusIntensity').textContent = interp.focus_intensity;
        document.getElementById('highAttention').textContent = interp.high_attention + '%';
        document.getElementById('mediumAttention').textContent = interp.medium_attention + '%';
    }

    // Show results
    resultsDiv.style.display = 'block';
}

function showError(message) {
    loadingDiv.style.display = 'none';
    uploadBox.style.display = 'none';
    resultsDiv.style.display = 'none';
    
    const errorMessage = document.getElementById('errorMessage');
    errorMessage.textContent = message;
    errorDiv.style.display = 'block';
}

function resetUpload() {
    uploadBox.style.display = 'block';
    resultsDiv.style.display = 'none';
    errorDiv.style.display = 'none';
    loadingDiv.style.display = 'none';
    imageInput.value = '';
}

function formatDiseaseLabel(label) {
    // Convert label to readable format
    // e.g., "Tomato_Early_blight" -> "Tomato - Early Blight"
    return label
        .replace(/_/g, ' ')
        .replace(/_(.*?)_/g, ' - ')
        .replace(/Tomato__/g, 'Tomato ')
        .replace(/Pepper__/g, 'Pepper ')
        .replace(/Potato___/g, 'Potato ')
        .split(' ')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
        .join(' ')
        .replace(/Tomato  /g, 'Tomato - ')
        .replace(/Pepper  /g, 'Pepper - ')
        .replace(/Potato  /g, 'Potato - ');
}

function toggleAIInfo() {
    const details = document.getElementById('aiInfoDetails');
    if (details.style.display === 'none') {
        details.style.display = 'block';
    } else {
        details.style.display = 'none';
    }
}
