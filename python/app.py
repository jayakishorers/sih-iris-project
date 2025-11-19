#!/usr/bin/env python3
"""
Flask API for Iris Recognition System
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import cv2
import numpy as np
import os
import tempfile
from main import IrisRecognitionSystem

app = Flask(__name__)
CORS(app)

# Initialize iris recognition system
iris_system = None

def init_system():
    global iris_system
    if iris_system is None:
        try:
            iris_system = IrisRecognitionSystem()
            print("Iris Recognition System initialized successfully!")
        except Exception as e:
            print(f"Failed to initialize system: {e}")
            iris_system = None

def decode_base64_image(image_data):
    """Decode base64 image data"""
    try:
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        # Decode image
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return image
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

@app.route('/api/iris-recognition', methods=['POST'])
def iris_recognition():
    """Process iris recognition request"""
    try:
        # Initialize system if not done
        if iris_system is None:
            init_system()
            if iris_system is None:
                return jsonify({
                    'success': False,
                    'message': 'System initialization failed'
                }), 500
        
        # Get image data from request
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
        
        # Save temporary image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            temp_path = temp_file.name
            cv2.imwrite(temp_path, image)
        
        try:
            # Process image through iris recognition system
            result = iris_system.identify_iris(temp_path, visualize=False)
            
            if result['identified']:
                # Return successful match
                best_match = result['best_match']
                return jsonify({
                    'success': True,
                    'user_id': best_match[0],
                    'confidence': float(best_match[1]),
                    'message': f'Iris matched: {best_match[0]}'
                })
            else:
                # No match found
                return jsonify({
                    'success': False,
                    'message': 'No matching iris found in database'
                })
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except Exception as e:
        print(f"Error in iris recognition: {e}")
        return jsonify({
            'success': False,
            'message': f'Processing error: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'system_initialized': iris_system is not None
    })

if __name__ == '__main__':
    print("Starting Iris Recognition Flask Server...")
    init_system()
    app.run(host='0.0.0.0', port=5001, debug=True)