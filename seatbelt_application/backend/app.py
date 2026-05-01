from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from pathlib import Path
import torch
from model_inference import initialize_detector, get_detector
import base64
from io import BytesIO
from PIL import Image

# ============================================================================
# FLASK APP CONFIGURATION
# ============================================================================

app = Flask(__name__)  # ✅ CORRECTED: Double underscore before and after
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'gif'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Create upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def draw_prediction_on_image(image, prediction_result):
    """
    Draw prediction on image
    """
    h, w = image.shape[:2]
    
    class_names = {0: 'No Seatbelt', 1: 'Seatbelt Detected'}
    class_colors = {0: (0, 0, 255), 1: (0, 255, 0)}
    
    class_id = prediction_result['class_id']
    confidence = prediction_result['confidence']
    
    color = class_colors[class_id]
    cv2.rectangle(image, (10, 10), (400, 100), color, -1)
    
    cv2.putText(image, f"Prediction: {class_names[class_id]}", 
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(image, f"Confidence: {confidence}%", 
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return image

def image_to_base64(image):
    """Convert OpenCV image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    image_base64 = base64.b64encode(buffer).decode('utf-8')
    return image_base64

def base64_to_image(base64_string):
    """Convert base64 string to OpenCV image"""
    image_data = base64.b64decode(base64_string)
    image = Image.open(BytesIO(image_data))
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return image

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'message': 'Seatbelt Detection API is running',
        'gpu_available': torch.cuda.is_available()
    }), 200

@app.route('/api/predict/image', methods=['POST'])
def predict_image():
    """Predict on uploaded image"""
    try:
        detector = get_detector()
        
        if detector is None:
            return jsonify({'error': 'Model not initialized'}), 500
        
        if 'image' not in request.files and 'image_base64' not in request.form:
            return jsonify({'error': 'No image provided'}), 400
        
        if 'image' in request.files:
            file = request.files['image']
            
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': 'File type not allowed'}), 400
            
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            image = cv2.imread(filepath)
            if image is None:
                return jsonify({'error': 'Failed to read image'}), 400
        
        elif 'image_base64' in request.form:
            try:
                image_base64 = request.form['image_base64']
                image = base64_to_image(image_base64)
            except Exception as e:
                return jsonify({'error': f'Invalid base64 image: {str(e)}'}), 400
        
        result, original_image = detector.predict(image)
        annotated_image = draw_prediction_on_image(original_image.copy(), result)
        annotated_base64 = image_to_base64(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        
        response = {
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'class_id': result['class_id'],
            'probabilities': {
                'no_seatbelt': result['no_seatbelt_prob'],
                'seatbelt': result['seatbelt_prob']
            },
            'annotated_image': f'data:image/jpeg;base64,{annotated_base64}'
        }
        
        if 'image' in request.files:
            os.remove(filepath)
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/webcam', methods=['POST'])
def predict_webcam():
    """Predict on webcam frame"""
    try:
        detector = get_detector()
        
        if detector is None:
            return jsonify({'error': 'Model not initialized'}), 500
        
        if 'frame' not in request.json:
            return jsonify({'error': 'No frame provided'}), 400
        
        try:
            frame_base64 = request.json['frame']
            frame = base64_to_image(frame_base64)
        except Exception as e:
            return jsonify({'error': f'Invalid frame: {str(e)}'}), 400
        
        result, original_image = detector.predict(frame)
        annotated_frame = draw_prediction_on_image(original_image.copy(), result)
        annotated_base64 = image_to_base64(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
        
        response = {
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'class_id': result['class_id'],
            'probabilities': {
                'no_seatbelt': result['no_seatbelt_prob'],
                'seatbelt': result['seatbelt_prob']
            },
            'annotated_frame': f'data:image/jpeg;base64,{annotated_base64}'
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """Predict on multiple images"""
    try:
        detector = get_detector()
        
        if detector is None:
            return jsonify({'error': 'Model not initialized'}), 500
        
        if 'images' not in request.json:
            return jsonify({'error': 'No images provided'}), 400
        
        images_base64 = request.json['images']
        
        if not isinstance(images_base64, list):
            return jsonify({'error': 'images must be a list'}), 400
        
        results = []
        
        for img_base64 in images_base64:
            try:
                image = base64_to_image(img_base64)
                result, _ = detector.predict(image)
                results.append(result)
            except Exception as e:
                results.append({'error': str(e)})
        
        return jsonify({
            'results': results,
            'total': len(results),
            'seatbelt_detected': sum(1 for r in results if r.get('class_id') == 1)
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':  # ✅ CORRECTED: Double underscore before and after
    # Initialize model
    model_path = 'models/seatbelt_cnn.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n" + "="*70)
    print("SEATBELT DETECTION - FLASK BACKEND")
    print("="*70)
    print(f"Initializing model from: {model_path}")
    print(f"Using device: {device}\n")
    
    try:
        initialize_detector(model_path, device)
        print("✅ Model initialized successfully!\n")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please make sure the model file exists at: models/seatbelt_cnn.pth")
        exit(1)
    
    print("="*70)
    print("Starting Flask server...")
    print("="*70 + "\n")
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )