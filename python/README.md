# Comprehensive AI-Based Iris Recognition System

A state-of-the-art iris recognition system built with modern AI techniques, featuring deep learning segmentation, multi-modal feature extraction, and advanced matching algorithms.

## 🌟 Features

### Core Capabilities
- **Deep Learning Iris Segmentation**: U-Net architecture for precise iris boundary detection
- **Multi-Modal Feature Extraction**: 
  - Gabor filter banks for texture analysis
  - Lightweight CNN for deep embeddings
  - Statistical texture features (LBP, moments)
- **Advanced Matching**: Combined similarity metrics with configurable weights
- **Real-Time Processing**: Live webcam recognition capabilities
- **Comprehensive Evaluation**: Performance metrics including FAR, FRR, EER

### Technical Highlights
- **Modular Architecture**: Clean, maintainable code structure
- **Robust Preprocessing**: Illumination normalization, reflection removal, enhancement
- **Iris Normalization**: Daugman's rubber sheet model implementation
- **Multiple Similarity Metrics**: Hamming distance, cosine similarity, Euclidean distance
- **Professional Visualization**: Results display and performance plots
- **Configuration Management**: JSON-based system configuration

## 📋 Requirements

### Python Dependencies
```
torch>=1.9.0
torchvision>=0.10.0
opencv-python>=4.5.0
numpy>=1.21.0
scikit-image>=0.18.0
matplotlib>=3.4.0
scipy>=1.7.0
pillow>=8.3.0
tqdm>=4.62.0
albumentations>=1.1.0
```

### System Requirements
- Python 3.7+
- GPU recommended (CUDA support) for optimal performance
- Webcam for real-time recognition (optional)

## 🚀 Quick Start

### 1. Installation
```bash
# Clone the repository
git clone <repository-url>
cd iris-recognition-system

# Install dependencies
pip install -r requirements.txt
```

### 2. Directory Structure Setup
```bash
python main.py --mode demo
```
This creates the necessary directory structure and sample models.

### 3. Basic Usage

#### Demo Mode
```bash
python main.py --mode demo
```

#### Enroll a User
```bash
# Single image
python main.py --mode enroll --user-id user001 --image path/to/iris.jpg

# Multiple images from dataset
python main.py --mode enroll --user-id user001 --dataset dataset/user001/
```

#### Identify an Iris
```bash
python main.py --mode identify --image path/to/query_iris.jpg
```

#### Verify Identity
```bash
python main.py --mode verify --image path/to/iris.jpg --user-id user001
```

#### Real-Time Recognition
```bash
python main.py --mode realtime --camera 0
```

#### Evaluate Performance
```bash
python main.py --mode evaluate --dataset test_dataset/
```

## 🏗️ System Architecture

### Module Overview

```
iris_recognition_system/
├── iris_segmentation.py     # U-Net segmentation model
├── feature_extraction.py    # Gabor filters + CNN embeddings
├── matching.py             # Multi-metric similarity matching
├── utils.py               # Preprocessing and visualization tools
├── main.py               # Complete system integration
├── config.json          # System configuration
└── requirements.txt     # Python dependencies
```

### Core Components

#### 1. Iris Segmentation (`iris_segmentation.py`)
- **U-Net Architecture**: Deep learning model for precise iris boundary detection
- **Traditional Fallback**: Hough circle detection as backup
- **Post-Processing**: Morphological operations for mask refinement

#### 2. Feature Extraction (`feature_extraction.py`)
- **Gabor Filter Bank**: Multi-orientation, multi-frequency texture analysis
- **CNN Embeddings**: Lightweight network for deep feature extraction
- **Iris Normalization**: Daugman's rubber sheet model
- **Texture Features**: LBP histograms and statistical moments

#### 3. Matching System (`matching.py`)
- **Multi-Metric Approach**: Combines Gabor, CNN, and texture similarities
- **Configurable Weights**: Adjustable contribution of each feature type
- **Database Management**: Efficient storage and retrieval of iris templates
- **Performance Evaluation**: FAR, FRR, EER calculations

#### 4. Utilities (`utils.py`)
- **Image Preprocessing**: Enhancement, reflection removal, illumination correction
- **Dataset Management**: Batch loading and organization
- **Visualization Tools**: Results display and performance plotting
- **Configuration Management**: JSON-based system settings

## 📊 Performance Metrics

The system tracks comprehensive performance metrics:

- **FAR (False Accept Rate)**: Percentage of impostor attempts accepted
- **FRR (False Reject Rate)**: Percentage of genuine attempts rejected
- **EER (Equal Error Rate)**: Point where FAR equals FRR
- **Accuracy**: Overall correct classification rate
- **ROC Curves**: Performance visualization across thresholds

## ⚙️ Configuration

System behavior can be customized via `config.json`:

```json
{
  "segmentation": {
    "model_type": "unet",
    "threshold": 0.5,
    "use_traditional_fallback": true
  },
  "feature_extraction": {
    "gabor_orientations": [0, 30, 60, 90, 120, 150],
    "gabor_frequencies": [0.1, 0.3, 0.5],
    "cnn_embedding_dim": 512,
    "normalization_size": [64, 512]
  },
  "matching": {
    "gabor_weight": 0.4,
    "cnn_weight": 0.4,
    "texture_weight": 0.2,
    "identification_threshold": 0.6,
    "verification_threshold": 0.65
  },
  "system": {
    "device": "auto",
    "batch_size": 1,
    "max_database_size": 10000
  }
}
```

## 📁 Dataset Format

Organize your iris images as follows:
```
dataset/
├── user001/
│   ├── iris_1.jpg
│   ├── iris_2.jpg
│   └── iris_3.jpg
├── user002/
│   ├── iris_1.jpg
│   └── iris_2.jpg
└── ...
```

### Supported Formats
- JPG/JPEG
- PNG
- BMP
- TIFF

### Image Requirements
- **Resolution**: Minimum 256x256 pixels recommended
- **Quality**: Clear iris visibility without excessive blur
- **Lighting**: Even illumination preferred
- **Eye State**: Open eye with visible iris region

## 🔧 Advanced Usage

### Custom Model Training

For production deployment, train models on labeled datasets:

#### 1. U-Net Segmentation Model
```python
from iris_segmentation import IrisUNet
# Train on iris segmentation dataset with ground truth masks
```

#### 2. CNN Feature Extraction Model
```python
from feature_extraction import IrisCNN
# Train on iris recognition dataset with identity labels
```

### Integration Examples

#### DBMS Integration
```python
# Custom database backend
class DatabaseManager:
    def save_template(self, user_id, features):
        # Save to your preferred database
        pass
    
    def retrieve_templates(self, user_id):
        # Retrieve from database
        pass
```

#### REST API Integration
```python
from flask import Flask, request, jsonify

app = Flask(__name__)
iris_system = IrisRecognitionSystem()

@app.route('/identify', methods=['POST'])
def identify_iris():
    # Process uploaded image
    result = iris_system.identify_iris(image_path)
    return jsonify(result)
```

### Performance Optimization

#### GPU Acceleration
```python
# Enable CUDA for faster processing
system = IrisRecognitionSystem()
# Models automatically use GPU if available
```

#### Batch Processing
```python
# Process multiple images efficiently
for image_path in image_list:
    result = system.process_single_image(image_path, save_results=False)
    # Process results...
```

## 🚨 Important Notes

### Model Training Requirements
- **The provided models are randomly initialized for demonstration**
- **For production use, train on labeled iris datasets:**
  - Iris segmentation: Need pixel-level iris masks
  - Feature extraction: Need iris images with identity labels
  - Recommended datasets: CASIA-Iris, IIT Delhi, MMU

### Security Considerations
- Store iris templates securely (encryption recommended)
- Implement secure database access controls
- Consider privacy regulations (GDPR, biometric data laws)
- Use secure communication protocols for network deployment

### Performance Expectations
- **Demo/Untrained Models**: Basic functionality demonstration
- **Trained Models**: Production-level accuracy (>95% typical)
- **Processing Speed**: ~1-2 seconds per image on modern hardware
- **Database Size**: Supports thousands of users efficiently

## 📈 Expected Performance (with trained models)

| Metric | Typical Range |
|--------|---------------|
| EER | 0.1% - 2.0% |
| FAR | 0.01% - 1.0% |
| FRR | 0.5% - 3.0% |
| Processing Time | 1-2 seconds |
| Database Capacity | 10,000+ users |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📜 License

This project is provided for educational and research purposes. For commercial use, ensure compliance with relevant patents and regulations.

## 🆘 Support

For issues and questions:
1. Check the existing documentation
2. Review the configuration settings
3. Verify your dataset format
4. Test with the demo mode first

## 🔗 References

1. Daugman, J. (2004). How iris recognition works. IEEE Transactions on circuits and systems for video technology.
2. Ronneberger, O., et al. (2015). U-Net: Convolutional networks for biomedical image segmentation.
3. Holistically-Nested Edge Detection (HED) for iris segmentation
4. Gabor filter applications in iris recognition
5. Modern deep learning approaches to biometric recognition

---

**Note**: This system provides a comprehensive framework for iris recognition research and development. For production deployment, ensure proper model training, security implementation, and regulatory compliance.