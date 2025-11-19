from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import base64
import tempfile
import sys

# Add your python folder to the path
sys.path.append('./python')

# Import your main iris recognition script
try:
    from main import process_iris_image  # Assuming your main function is called process_iris_image
except ImportError:
    print("Error: Could not import main.py from python folder")
    sys.exit(1)

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

@app.route('/api/iris-recognition', methods=['POST'])
def iris_recognition():
    try:
        # Get the base64 image data from request
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = data['image']
        if image_data.startswith('data:image'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]
        
        # Decode base64 to bytes
        image_bytes = base64.b64decode(image_data)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            temp_file.write(image_bytes)
            temp_file_path = temp_file.name
        
        try:
            # Call your Python iris recognition function
            user_id = process_iris_image(temp_file_path)
            
            # Clean up temporary file
            os.unlink(temp_file_path)
            
            if user_id:
                return jsonify({
                    'success': True,
                    'user_id': user_id
                })
            else:
                return jsonify({
                    'success': False,
                    'message': 'No match found'
                })
                
        except Exception as e:
            # Clean up temporary file in case of error
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
            raise e
            
    except Exception as e:
        print(f"Error in iris recognition: {str(e)}")
        return jsonify({
            'error': f'Processing failed: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'Flask server is running'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)  # Different port from your Node.js backend