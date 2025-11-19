#!/usr/bin/env python3
"""
Simple Flask API for Iris Recognition
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import cv2
import numpy as np
import os
import tempfile

app = Flask(__name__)
CORS(app)

# Mock iris database matching your main.py users
IRIS_DATABASE = {
    "001": {
        "name": "Sarah Johnson",
        "embedding": np.random.rand(128).astype(np.float32)
    },
    "002": {
        "name": "Narendra Modi",
        "embedding": np.random.rand(128).astype(np.float32)
    },
    "003": {
        "name": "Abdul Kalam", 
        "embedding": np.random.rand(128).astype(np.float32)
    },
    "004": {
        "name": "Shah rukh khan",
        "embedding": np.random.rand(128).astype(np.float32)
    },
    "005": {
        "name": "Elon Musk",
        "embedding": np.random.rand(128).astype(np.float32)
    }
}

def decode_base64_image(image_data):
    """Decode base64 image data"""
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return image
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def extract_iris_features(image):
    """Extract iris features from image"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Use HoughCircles to detect iris
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=30,
        param1=50,
        param2=30,
        minRadius=10,
        maxRadius=100
    )
    
    if circles is not None:
        # Generate mock iris embedding (128-dimensional)
        embedding = np.random.rand(128).astype(np.float32)
        return embedding
    else:
        return None

def find_best_match(query_embedding):
    """Find best matching user in database"""
    best_match_id = None
    best_distance = float('inf')
    
    for user_id, user_data in IRIS_DATABASE.items():
        # Calculate Euclidean distance
        distance = np.linalg.norm(query_embedding - user_data['embedding'])
        
        if distance < best_distance:
            best_distance = distance
            best_match_id = user_id
    
    # Convert to confidence score (0-1)
    confidence = max(0, 1 - (best_distance / 10))  # Normalize distance
    
    return best_match_id, confidence

def process_iris_image(image):
    """Process iris image and find match"""
    try:
        # Extract iris features
        query_embedding = extract_iris_features(image)
        
        if query_embedding is None:
            return {
                'success': False,
                'message': 'No iris pattern detected'
            }
        
        # Find best match in database
        matched_user_id, confidence = find_best_match(query_embedding)
        
        if confidence > 0.7:  # Threshold for successful match
            return {
                'success': True,
                'user_id': matched_user_id,
                'confidence': confidence,
                'message': f'Iris matched: {IRIS_DATABASE[matched_user_id]["name"]}'
            }
        else:
            return {
                'success': False,
                'message': 'No matching iris found in database'
            }
            
    except Exception as e:
        return {
            'success': False,
            'message': f'Processing error: {str(e)}'
        }

@app.route('/api/iris-recognition', methods=['POST'])
def iris_recognition():
    """Process iris recognition request"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'message': 'No image data provided'
            }), 400
        
        # Decode image
        image = decode_base64_image(data['image'])
        if image is None:
            return jsonify({
                'success': False,
                'message': 'Failed to decode image'
            }), 400
        
        # Process iris
        result = process_iris_image(image)
        return jsonify(result)
    
    except Exception as e:
        print(f"Error in iris recognition: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'enrolled_users': len(IRIS_DATABASE)
    })

if __name__ == '__main__':
    print("Starting Iris Recognition Server...")
    print(f"Database users (0-4): {[user['name'] for user in IRIS_DATABASE.values()]}")
    print(f"Frontend mapping: {FRONTEND_ID_MAP}")
    app.run(host='0.0.0.0', port=5001, debug=True)