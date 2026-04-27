import os
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from src.utils import load_config
from src.gradcam import make_gradcam_heatmap, save_and_display_gradcam
from PIL import Image
import json

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('outputs/gradcam/single', exist_ok=True)

# Load model and config once at startup
cfg = load_config('config.yaml')
img_size = cfg.get('image_size', 224)
train_dir = cfg.get('train_dir', 'data/train')
model_dir = cfg.get('model_dir', 'models')
model_path = os.path.join(model_dir, 'best_model.h5')
model = load_model(model_path)
labels = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_last_conv_layer():
    """Find the last convolutional layer in the model"""
    last_conv = None
    for layer in reversed(model.layers):
        out_shape = getattr(layer, 'output_shape', None)
        name = getattr(layer, 'name', '')
        if out_shape and isinstance(out_shape, (list, tuple)) and len(out_shape) >= 4:
            last_conv = layer.name
            break
        if 'conv' in name.lower() or 'block_' in name.lower():
            last_conv = layer.name
            break
    if last_conv is None:
        for name in ['block_16_project', 'Conv_1', 'conv_pw_13_relu']:
            try:
                _ = model.get_layer(name)
                last_conv = name
                break
            except Exception:
                continue
    if last_conv is None:
        raise ValueError('No convolutional layer found in model')
    return last_conv


def analyze_gradcam_heatmap(heatmap):
    """Analyze Grad-CAM heatmap to provide insights"""
    # Normalize heatmap to 0-1
    heatmap_min = heatmap.min()
    heatmap_max = heatmap.max()
    heatmap_normalized = (heatmap - heatmap_min) / (heatmap_max - heatmap_min + 1e-5)
    
    # Calculate statistics
    high_attention = np.sum(heatmap_normalized > 0.7) / heatmap_normalized.size
    medium_attention = np.sum((heatmap_normalized > 0.4) & (heatmap_normalized <= 0.7)) / heatmap_normalized.size
    
    # Determine focus intensity
    if high_attention > 0.3:
        focus_intensity = "Very Strong - Model found very distinct disease features"
    elif high_attention > 0.15:
        focus_intensity = "Strong - Model clearly identified disease characteristics"
    elif medium_attention > 0.4:
        focus_intensity = "Moderate - Model found some notable disease indicators"
    else:
        focus_intensity = "Dispersed - Disease features are spread across the leaf"
    
    return {
        'high_attention_percent': round(high_attention * 100, 1),
        'medium_attention_percent': round(medium_attention * 100, 1),
        'focus_intensity': focus_intensity,
        'max_activation': round(float(heatmap_normalized.max()), 3)
    }


def get_disease_explanation(disease_label, heatmap_analysis):
    """Provide human-readable explanation of what the AI found"""
    
    disease_insights = {
        'Potato___Early_blight': {
            'disease_name': 'Potato Early Blight',
            'description': '''Early blight (Alternaria solani) is characterized by:
• Target-like concentric ring lesions (bullseye pattern) on older leaves
• Lesions typically 5-10mm in diameter with dark brown centers and yellow halos
• Rings appear like tree rings under magnification
• Lesions usually start on lower leaves and progress upward
• Affected leaves may yellow and drop prematurely
• Spores spread via water splash and wind, most severe in warm, wet conditions
• Lesions often surrounded by yellow margins that expand over time''',
            'what_ai_saw': f"The AI identified {heatmap_analysis['high_attention_percent']}% of the leaf as high-importance regions. The RED areas (high attention) show where the model detected the characteristic concentric ring patterns, target-like lesion centers, and the color transitions between healthy tissue and diseased areas typical of early blight."
        },
        'Potato___Late_blight': {
            'disease_name': 'Potato Late Blight',
            'description': '''Late blight (Phytophthora infestans) appears as:
• Water-soaked lesions starting at leaf tips, margins, or veins
• Lesions spread rapidly, appearing watery and dark green to black
• White fungal growth (sporangia) visible on leaf undersides in high humidity
• Affected areas may collapse and blacken within hours
• Entire leaves can wilt and turn brown/black very quickly
• Distinctive musty or fishy smell near affected tissue
• Most severe during cool, wet weather (15-20°C)
• Can cause complete crop failure if left untreated
• Often accompanies similar symptoms on stems and tubers''',
            'what_ai_saw': f"The model focused on {heatmap_analysis['high_attention_percent']}% of critical regions. The RED zones indicate where the AI detected the water-soaked appearance, dark discoloration, irregular lesion patterns, and the rapid progression characteristics typical of late blight infection."
        },
        'Potato___healthy': {
            'disease_name': 'Healthy Potato Leaf',
            'description': '''A healthy potato leaf exhibits:
• Uniform bright green coloration across the entire leaf surface
• Smooth, turgid (firm) leaf tissue with no spots, lesions, or discoloration
• No visible fungal growth, mold, or abnormal markings
• Clear leaf veins visible with consistent vein color
• No yellowing, browning, or wilting
• Leaves maintain crisp edges without browning or curling
• No water-soaked areas or dark patches
• Normal leaf texture without unusual spots or patterns
• Glossy appearance on leaf surface''',
            'what_ai_saw': f"The AI analyzed the leaf texture and color uniformity. Lower attention regions suggest the model confirmed healthy leaf characteristics across the surface. The absence of concentrated high-attention zones indicates the absence of disease symptoms or abnormal patterns."
        },
        'Tomato_Early_blight': {
            'disease_name': 'Tomato Early Blight',
            'description': '''Tomato early blight (Alternaria solani) shows:
• Circular to slightly angular lesions with concentric rings (target-like patterns)
• Lesions appear as brown rings with alternating light and dark bands
• Yellow halo often surrounds lesions, expanding outward
• Lesions range from 5-20mm diameter and coalesce on heavily infected leaves
• Primarily affects older, lower leaves first
• Lesions have a "sunken" appearance in the center
• Under humid conditions, fine gray fungal growth appears on lesion surface
• Can cause severe defoliation if untreated
• Most damaging during warm days and cool, wet nights''',
            'what_ai_saw': f"The model detected {heatmap_analysis['high_attention_percent']}% high-importance zones. The BRIGHT RED areas show where the AI found the distinctive concentric ring patterns, target-like lesion structures, yellow halo formations, and the color gradients from healthy to diseased tissue typical of tomato early blight."
        },
        'Tomato_Late_blight': {
            'disease_name': 'Tomato Late Blight',
            'description': '''Tomato late blight (Phytophthora infestans) causes:
• Water-soaked, dark green to black lesions appearing suddenly
• Irregular shaped lesions that spread very rapidly (hours to days)
• Characteristic white fungal growth (sporangia) on undersides of affected leaves
• Greasy appearance on lesion margins, especially on leaf undersides
• Affected leaf tissue collapses and turns brown to black
• Often starts at leaf margins or tips before spreading inward
• Can affect flowers, stems, and fruit causing complete fruit rot
• Distinctive musty, unpleasant odor from affected tissue
• Worst during cool (15-20°C), wet weather with high humidity
• Can destroy entire crops in favorable conditions''',
            'what_ai_saw': f"The AI identified {heatmap_analysis['high_attention_percent']}% critical regions. Red zones show where the model detected water-soaked lesion borders, dark discoloration patterns, color transitions indicating tissue death, and the spread characteristics of late blight infection."
        },
        'Tomato_Bacterial_spot': {
            'disease_name': 'Tomato Bacterial Spot',
            'description': '''Bacterial spot on tomato (Xanthomonas) shows:
• Small, dark brown to black, slightly raised spots
• Greasy, water-soaked appearance around lesions
• Yellow haloes surrounding each lesion (chlorotic zones)
• Lesions typically 1-3mm in diameter but can coalesce
• Lesions have a distinctive circular to slightly angular shape
• Often appear on veins and vein margins
• Can affect both leaf surfaces but more visible on undersides
• Spots may have a papery, dried appearance in center
• Severe infections can cause yellowing and premature leaf drop
• Spreads via water splash and tools; worst in wet conditions with overhead irrigation''',
            'what_ai_saw': f"The model found {heatmap_analysis['high_attention_percent']}% high-attention areas. RED regions indicate where the AI detected the small dark lesions, yellow halo formations, the greasy appearance characteristics, and the color contrast between diseased spots and healthy leaf tissue typical of bacterial infection."
        },
        'Tomato_healthy': {
            'disease_name': 'Healthy Tomato Leaf',
            'description': '''Healthy tomato leaves display:
• Vibrant, uniform dark green color without any spots or discoloration
• Smooth leaf surface with no lesions, pustules, or abnormal markings
• Leaves appear crisp and firm (turgid) without wilting
• Clear, visible vein structure with consistent coloration
• No yellowing, browning, or necrotic areas
• No visible fungal growth, mold, or bacterial slime
• Smooth leaf margins without browning or curling
• No water-soaked areas or unusual wet patches
• Glossy appearance with normal leaf texture
• Strong petiole attachment with no premature drop''',
            'what_ai_saw': f"The AI confirmed leaf health by analyzing uniform green coloration and texture consistency. The attention distribution suggests normal, disease-free tissue characteristics. Absence of concentrated high-attention zones indicates no disease symptoms or abnormal patterns detected."
        },
        'Tomato__Target_Spot': {
            'disease_name': 'Tomato Target Spot',
            'description': '''Target spot (Corynespora cassiicola) appears as:
• Circular to slightly angular lesions resembling early blight
• Dark brown concentric rings creating a "target" or "bullseye" pattern
• Yellow halos surrounding each lesion
• Lesions 5-15mm in diameter, often with a light brown center
• Watery appearance, especially on leaf undersides
• Lesions may have a sunken appearance
• Fine dark fungal growth visible on lesion surface under magnification
• Can coalesce on severely infected leaves
• Starts on lower leaves and progresses upward
• Most severe in warm, wet conditions with high humidity''',
            'what_ai_saw': f"The model detected {heatmap_analysis['high_attention_percent']}% important regions. RED zones show where the AI identified the target/bullseye lesion patterns, concentric ring structures, yellow halos, and color transitions characteristic of target spot disease."
        },
        'Tomato__Tomato_mosaic_virus': {
            'disease_name': 'Tomato Mosaic Virus (TMV)',
            'description': '''Tomato mosaic virus causes:
• Mosaic-like mottling with alternating light and dark green patches
• Irregular patterns of yellowing and light green coloration
• Leaves appear crinkled, distorted, or curled
• Downward cupping or rolling of leaf margins common
• Leaves may be smaller than normal (stunting)
• Yellow or light green areas alternate with darker green areas creating mosaic
• No circular lesions or distinct spots like fungal diseases
• Veins may appear lighter colored than surrounding tissue
• Plant growth is severely stunted
• Viral infection affects entire plant, not just individual leaves''',
            'what_ai_saw': f"The AI identified {heatmap_analysis['high_attention_percent']}% of affected regions. RED areas show where the model detected the mosaic-like mottling patterns, irregular yellowing, color gradients, and the systemic discoloration patterns characteristic of viral infection rather than fungal disease."
        },
        'Tomato__Tomato_YellowLeaf__Curl_Virus': {
            'disease_name': 'Tomato Yellow Leaf Curl Virus (TYLCV)',
            'description': '''TYLCV causes characteristic symptoms:
• Uniform yellowing of leaf tissue starting from margins and tips
• Severe upward curling of leaf margins and leaf blade
• Stunting of entire plant growth
• Yellow coloration particularly intense at leaf margins
• Leaves become small, thick, and leathery in texture
• Purple or reddish discoloration may develop on leaf undersides
• No distinct lesions or spots like fungal diseases
• Veins may remain greener than surrounding tissue
• Plant produces fewer flowers and fruits
• Symptoms appear on all leaves but are more severe on new growth
• Spread by whiteflies, causing epidemic infections''',
            'what_ai_saw': f"The model detected {heatmap_analysis['high_attention_percent']}% distinctive regions. RED zones show where the AI identified the characteristic yellow coloration, leaf curling patterns, margin yellowing, and the systemic discoloration indicative of begomovirus infection."
        },
        'Tomato_Leaf_Mold': {
            'disease_name': 'Tomato Leaf Mold',
            'description': '''Leaf mold (Passalora fulva, formerly Cladosporium) appears as:
• Light yellow spots initially appearing on upper leaf surface
• Dark olive-brown to gray fungal growth on undersides of lesions
• Spots become pale yellow or light brown on upper surface
• Dense fungal sporulation visible on leaf undersides (velvet-like)
• Lesions confined between leaf veins (angular appearance)
• No distinct rings or concentric patterns
• Lesions may coalesce into larger dead areas on severely infected leaves
• Affected tissue becomes thin and may drop out, creating shot-hole effect
• Most severe in high humidity and warm conditions
• Primarily affects older leaves first, progressing upward''',
            'what_ai_saw': f"The AI detected {heatmap_analysis['high_attention_percent']}% affected regions. RED zones indicate where the model identified the pale yellow upper surface patches, angular lesion shapes confined between veins, and the characteristic fungal growth patterns of leaf mold infection."
        },
        'Tomato_Septoria_leaf_spot': {
            'disease_name': 'Tomato Septoria Leaf Spot',
            'description': '''Septoria leaf spot (Septoria lycopersici) shows:
• Small, circular lesions with dark brown to black borders
• Light tan or gray centers with concentric rings or zones
• Lesions typically 1-3mm in diameter, very numerous on affected leaves
• Small dark spore-producing structures (pycnidia) visible in lesion centers
• Yellow halo may develop around lesions
• Lesions start on lower leaves and progress upward
• High fungal reproduction creates sooty appearance on leaf surface
• Affected leaves may yellow and drop prematurely
• Can cause severe defoliation if untreated
• Spread by water splash; most severe in wet conditions''',
            'what_ai_saw': f"The model identified {heatmap_analysis['high_attention_percent']}% important regions. RED zones show where the AI detected the numerous small circular lesions, concentric ring patterns, dark borders, and the dense fungal production characteristic of Septoria infection."
        },
        'Tomato_Spider_mites_Two_spotted_spider_mite': {
            'disease_name': 'Two-Spotted Spider Mite Damage',
            'description': '''Spider mite damage (Tetranychus urticae) causes:
• Fine stippling or mottling appearing as tiny pale spots
• Overall yellowing or bronzing of leaf tissue
• Fine spider webbing visible on undersides and between leaves
• Leaves become pale, yellowed, or bronze-colored gradually
• Severe infestation causes leaves to dry up and drop
• Damage appears more on lower leaves initially
• Leaf surface may have a dusty, speckled appearance
• No distinct lesions like fungal diseases
• Damage increases rapidly in hot, dry conditions
• Mites often visible as tiny moving dots on webbing or leaf surface''',
            'what_ai_saw': f"The AI detected {heatmap_analysis['high_attention_percent']}% affected regions. RED zones indicate where the model identified the stippled/mottled appearance, yellowing patterns, and the color gradients from yellowing rather than sharp lesion boundaries characteristic of spider mite damage."
        },
        'Pepper__bell___Bacterial_spot': {
            'disease_name': 'Pepper Bacterial Spot',
            'description': '''Bacterial spot on pepper (Xanthomonas) presents as:
• Small, dark brown to black spots with a greasy, water-soaked appearance
• Spots are typically 1-3mm in diameter, slightly raised and papery
• Distinctive yellow chlorotic (yellowing) halos surrounding each spot
• Spots may coalesce on severely infected leaves creating larger dead areas
• Lesions have a characteristic "shot-hole" appearance as tissue dies and drops out
• Most visible on leaf undersides but affects both surfaces
• Vein-associated infections common, spreading along vein tissue
• Can cause severe leaf yellowing and premature defoliation
• Also affects flowers, fruit, and stems causing similar symptoms
• Spread via water splash, tools, and contaminated seeds
• Worst in warm, wet conditions with overhead irrigation''',
            'what_ai_saw': f"The model identified {heatmap_analysis['high_attention_percent']}% important regions. RED zones show where the AI detected the small dark bacterial lesions, yellow halo formations characteristic of bacterial infection, the greasy/water-soaked appearance, and the color contrast between diseased spots and healthy pepper leaf tissue."
        },
        'Pepper__bell___healthy': {
            'disease_name': 'Healthy Pepper Leaf',
            'description': '''A healthy pepper leaf shows:
• Bright to medium green coloration uniformly across the leaf surface
• Smooth, glossy appearance with no spots, lesions, or discoloration
• Firm, turgid leaf tissue that doesn't wilt or droop
• Clear, well-defined leaf veins with consistent green coloration
• No yellowing, browning, or necrotic (dead) areas
• No visible fungal growth, bacterial ooze, or abnormal growth
• Smooth leaf margins without browning, curling, or damage
• No water-soaked areas or unusual wet patches
• Leaves appear robust with normal size and shape for pepper variety
• Strong attachment to petiole with no premature leaf drop''',
            'what_ai_saw': f"The AI confirmed pepper leaf health by analyzing uniform green coloration and consistent texture throughout. Lower high-attention percentages indicate the model found normal, disease-free tissue characteristics. Absence of concentrated red zones suggests no disease symptoms or abnormal patterns detected."
        }
    }
    
    # Get explanation or provide generic one
    if disease_label in disease_insights:
        insight = disease_insights[disease_label]
    else:
        # Generic explanation for unlisted diseases
        insight = {
            'disease_name': disease_label.replace('_', ' '),
            'description': 'Leaf disease detected. Look for unusual spots, discoloration, lesions, wilting, or abnormal patterns on the leaf surface.',
            'what_ai_saw': f"The AI focused on {heatmap_analysis['high_attention_percent']}% of high-importance leaf regions (shown in RED on the heatmap). These areas contain the distinctive features that led to this diagnosis."
        }
    
    return insight


def analyze_gradcam_heatmap(heatmap):
    """Analyze Grad-CAM heatmap to provide insights"""
    # Normalize heatmap to 0-1
    heatmap_min = heatmap.min()
    heatmap_max = heatmap.max()
    heatmap_normalized = (heatmap - heatmap_min) / (heatmap_max - heatmap_min + 1e-5)
    
    # Calculate statistics
    high_attention = np.sum(heatmap_normalized > 0.7) / heatmap_normalized.size
    medium_attention = np.sum((heatmap_normalized > 0.4) & (heatmap_normalized <= 0.7)) / heatmap_normalized.size
    
    # Determine focus intensity
    if high_attention > 0.3:
        focus_intensity = "Very Strong - Model found very distinct disease features"
    elif high_attention > 0.15:
        focus_intensity = "Strong - Model clearly identified disease characteristics"
    elif medium_attention > 0.4:
        focus_intensity = "Moderate - Model found some notable disease indicators"
    else:
        focus_intensity = "Dispersed - Disease features are spread across the leaf"
    
    return {
        'high_attention_percent': round(high_attention * 100, 1),
        'medium_attention_percent': round(medium_attention * 100, 1),
        'focus_intensity': focus_intensity,
        'max_activation': round(float(heatmap_normalized.max()), 3)
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: jpg, jpeg, png, gif'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and preprocess image
        img = image.load_img(filepath, target_size=(img_size, img_size))
        x = image.img_to_array(img)
        x_proc = np.expand_dims(x, axis=0) / 255.0
        
        # Make prediction
        preds = model.predict(x_proc, verbose=0)[0]
        idx = int(np.argmax(preds))
        predicted_label = labels[idx]
        confidence = float(preds[idx])
        
        # Get all predictions with confidence scores
        all_predictions = []
        for i, label in enumerate(labels):
            all_predictions.append({
                'label': label,
                'confidence': float(preds[i])
            })
        all_predictions = sorted(all_predictions, key=lambda x: x['confidence'], reverse=True)
        
        # Generate Grad-CAM
        last_conv = get_last_conv_layer()
        heatmap = make_gradcam_heatmap(x_proc, model, last_conv, pred_index=idx)
        
        # Analyze heatmap for interpretation
        heatmap_analysis = analyze_gradcam_heatmap(heatmap)
        
        # Save Grad-CAM
        base_filename = os.path.splitext(filename)[0]
        gradcam_path = os.path.join('outputs/gradcam/single', f'{base_filename}_gradcam.jpg')
        save_and_display_gradcam(filepath, heatmap, cam_path=gradcam_path)
        
        # Return results
        return jsonify({
            'success': True,
            'predicted_label': predicted_label,
            'confidence': round(confidence, 4),
            'confidence_percentage': round(confidence * 100, 2),
            'all_predictions': all_predictions[:5],  # Top 5 predictions
            'gradcam_image': f'/gradcam/{base_filename}_gradcam.jpg',
            'upload_image': f'/uploads/{filename}',
            'interpretation': {
                'focus_intensity': heatmap_analysis['focus_intensity'],
                'high_attention': heatmap_analysis['high_attention_percent'],
                'medium_attention': heatmap_analysis['medium_attention_percent'],
                'max_activation': heatmap_analysis['max_activation'],
                'explanation': get_disease_explanation(predicted_label, heatmap_analysis)
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/get-labels', methods=['GET'])
def get_labels():
    return jsonify({'labels': labels})


@app.route('/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/gradcam/<filename>')
def serve_gradcam(filename):
    return send_from_directory('outputs/gradcam/single', filename)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
