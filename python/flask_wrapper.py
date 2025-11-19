#!/usr/bin/env python3
"""
Flask wrapper for existing main.py iris recognition system
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import cv2
import numpy as np
import tempfile
import os
from main import IrisRecognitionSystem

app = Flask(__name__)
CORS(app)

# Initialize iris system
iris_system = None

def init_iris_system():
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
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        return image
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

@app.route('/api/iris-recognition', methods=['POST'])
def iris_recognition():
    """Process iris recognition using main.py system"""
    try:
        if iris_system is None:
            init_iris_system()
            if iris_system is None:
                return jsonify({
                    'success': False,
                    'message': 'System initialization failed'
                }), 500
        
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
            # Use your main.py iris recognition system
            result = iris_system.identify_iris(temp_path, visualize=False)
            
            if result['identified']:
                best_match = result['best_match']
                user_id = best_match[0]
                
                # Map database IDs to frontend IDs
                # Your system returns "002" which should map to frontend "002"
                frontend_user_id = user_id
                
                # If your database uses different IDs, adjust mapping here
                if user_id.isdigit() and len(user_id) <= 2:
                    frontend_user_id = f"{int(user_id):03d}"  # Convert "2" to "002"
                
                return jsonify({
                    'success': True,
                    'user_id': frontend_user_id,
                    'confidence': float(best_match[1]),
                    'message': f'Iris matched: User {frontend_user_id}',
                    'match_details': best_match[2] if len(best_match) > 2 else {}
                })
            else:
                return jsonify({
                    'success': False,
                    'message': 'No matching iris found in database'
                })
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in iris recognition: {e}")
        print(f"Full traceback: {error_details}")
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
    print("Starting Flask wrapper for main.py iris system...")
    init_iris_system()
    app.run(host='0.0.0.0', port=5001, debug=True)