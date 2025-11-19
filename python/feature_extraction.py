import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from sklearn.preprocessing import normalize
import math
from typing import Tuple, List, Optional

# Set fixed seeds for reproducible results
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

class GaborFilterBank:
    """Gabor filter bank for iris texture analysis"""
    
    def __init__(self, 
                 orientations: List[float] = [0, 30, 60, 90, 120, 150],
                 frequencies: List[float] = [0.1, 0.3, 0.5],
                 kernel_size: int = 31):
        """
        Initialize Gabor filter bank
        
        Args:
            orientations: List of orientations in degrees
            frequencies: List of spatial frequencies
            kernel_size: Size of Gabor kernel
        """
        self.orientations = orientations
        self.frequencies = frequencies
        self.kernel_size = kernel_size
        self.filters = self._create_gabor_filters()
    
    def _create_gabor_filters(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Create bank of Gabor filters"""
        filters = []
        
        for freq in self.frequencies:
            for orientation in self.orientations:
                # Convert orientation to radians
                theta = math.radians(orientation)
                
                # Create Gabor filter
                kernel_real = cv2.getGaborKernel(
                    (self.kernel_size, self.kernel_size),
                    sigma=2.0,
                    theta=theta,
                    lambd=1.0/freq,
                    gamma=0.5,
                    psi=0,
                    ktype=cv2.CV_32F
                )
                
                kernel_imag = cv2.getGaborKernel(
                    (self.kernel_size, self.kernel_size),
                    sigma=2.0,
                    theta=theta,
                    lambd=1.0/freq,
                    gamma=0.5,
                    psi=math.pi/2,
                    ktype=cv2.CV_32F
                )
                
                filters.append((kernel_real, kernel_imag))
        
        return filters
    
    def apply_gabor_filters(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gabor filter bank to image
        
        Args:
            image: Input grayscale image
            
        Returns:
            gabor_responses: Array of Gabor filter responses
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Normalize image
        image = image.astype(np.float32) / 255.0
        
        responses = []
        
        for kernel_real, kernel_imag in self.filters:
            # Apply real and imaginary parts of Gabor filter
            response_real = cv2.filter2D(image, cv2.CV_32F, kernel_real)
            response_imag = cv2.filter2D(image, cv2.CV_32F, kernel_imag)
            
            # Compute magnitude response
            magnitude = np.sqrt(response_real**2 + response_imag**2)
            responses.append(magnitude)
        
        return np.array(responses)

class IrisNormalization:
    """Daugman's rubber sheet model for iris normalization"""
    
    @staticmethod
    def normalize_iris(image: np.ndarray, 
                      iris_center: Tuple[int, int], 
                      iris_radius: int,
                      pupil_center: Optional[Tuple[int, int]] = None,
                      pupil_radius: Optional[int] = None,
                      radial_res: int = 64,
                      angular_res: int = 512) -> np.ndarray:
        """
        Normalize iris using Daugman's rubber sheet model
        
        Args:
            image: Input iris image
            iris_center: Center of iris (x, y)
            iris_radius: Radius of iris
            pupil_center: Center of pupil (optional)
            pupil_radius: Radius of pupil (optional)
            radial_res: Radial resolution
            angular_res: Angular resolution
            
        Returns:
            normalized_iris: Normalized iris image
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use iris center as pupil center if not provided
        if pupil_center is None:
            pupil_center = iris_center
        if pupil_radius is None:
            pupil_radius = iris_radius // 3  # Approximate pupil radius
        
        normalized = np.zeros((radial_res, angular_res), dtype=np.float32)
        
        for r in range(radial_res):
            for theta in range(angular_res):
                # Convert to polar coordinates
                angle = 2 * math.pi * theta / angular_res
                
                # Linear interpolation between pupil and iris boundaries
                radius_ratio = r / radial_res
                
                # Calculate actual radius
                actual_radius = pupil_radius + radius_ratio * (iris_radius - pupil_radius)
                
                # Calculate Cartesian coordinates
                x = int(iris_center[0] + actual_radius * math.cos(angle))
                y = int(iris_center[1] + actual_radius * math.sin(angle))
                
                # Check bounds and sample pixel
                if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                    normalized[r, theta] = image[y, x]
        
        return normalized
class IrisCNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=46, embedding_dim=512):
        """
        Iris CNN for feature extraction and classification.

        Args:
            in_channels (int): Number of input channels (1 for grayscale, 3 for RGB)
            num_classes (int): Number of classes for classification
            embedding_dim (int): Dimension of the embedding vector
        """
        super(IrisCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        # Fully connected layers
        self.fc1 = nn.Linear(256, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, embedding_dim)

        # Classifier head
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        # Convolution + BatchNorm + ReLU + Pooling
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.max_pool2d(x, 2)

        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.max_pool2d(x, 2)

        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.max_pool2d(x, 2)

        x = torch.relu(self.bn4(self.conv4(x)))
        x = F.adaptive_avg_pool2d(x, (1, 1))

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        embeddings = self.fc2(x)

        # Normalize embeddings
        embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)

        # Classification logits
        logits = self.classifier(embeddings)

        return logits, embeddings

class IrisFeatureExtractor:
    """Complete iris feature extraction pipeline"""
    
    def __init__(self, 
                 device: str = 'cpu',
                 cnn_model_path: Optional[str] = None):
        """
        Initialize feature extractor
        
        Args:
            device: Computing device ('cpu' or 'cuda')
            cnn_model_path: Path to pre-trained CNN model
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Initialize Gabor filter bank
        self.gabor_bank = GaborFilterBank()
        
        # Initialize CNN model (match trained model with 1000 classes)
        self.cnn_model = IrisCNN(in_channels=3, num_classes=1000, embedding_dim=512).to(self.device)
        
        # Load pre-trained CNN weights if available
        if cnn_model_path:
            try:
                self.cnn_model.load_state_dict(torch.load(cnn_model_path, map_location=self.device))
                print(f"Loaded pre-trained CNN model from {cnn_model_path}")
            except FileNotFoundError:
                print(f"CNN model file {cnn_model_path} not found. Using randomly initialized weights.")
                print("Note: For production use, train the CNN model on iris recognition dataset.")
        
        self.cnn_model.eval()
    
    def extract_gabor_features(self, 
                             normalized_iris: np.ndarray,
                             block_size: int = 8) -> np.ndarray:
        """
        Extract Gabor-based features from normalized iris
        
        Args:
            normalized_iris: Normalized iris image
            block_size: Size of blocks for feature extraction
            
        Returns:
            binary_template: Binary iris template for Hamming distance matching
        """
        # Apply Gabor filter bank
        gabor_responses = self.gabor_bank.apply_gabor_filters(normalized_iris)
        
        # Extract local features using sliding window
        h, w = normalized_iris.shape
        n_blocks_h = h // block_size
        n_blocks_w = w // block_size
        
        features = []
        
        for response in gabor_responses:
            for i in range(n_blocks_h):
                for j in range(n_blocks_w):
                    # Extract block
                    block = response[i*block_size:(i+1)*block_size,
                                  j*block_size:(j+1)*block_size]
                    
                    # Compute local statistics
                    mean_val = np.mean(block)
                    std_val = np.std(block)
                    
                    # Create binary features based on comparison with local statistics
                    binary_block = (block > mean_val).astype(int)
                    features.extend(binary_block.flatten())
        
        # Convert to binary template
        binary_template = np.array(features, dtype=np.uint8)
        
        return binary_template
    
    def extract_cnn_features(self, 
                           normalized_iris: np.ndarray) -> np.ndarray:
        """
        Extract CNN-based embeddings from normalized iris
        
        Args:
            normalized_iris: Normalized iris image
            
        Returns:
            embedding: CNN feature embedding
        """
        # Prepare input tensor - convert grayscale to RGB for trained model
        if len(normalized_iris.shape) == 2:
            # Convert grayscale to RGB by repeating channels
            rgb_image = np.stack([normalized_iris, normalized_iris, normalized_iris], axis=0)
            input_tensor = torch.from_numpy(rgb_image).float().unsqueeze(0)
        else:
            input_tensor = torch.from_numpy(normalized_iris).float().unsqueeze(0)
        
        # Ensure proper normalization
        if input_tensor.max() > 1:
            input_tensor = input_tensor / 255.0
        
        # Resize to match training size (224x224)
        input_tensor = torch.nn.functional.interpolate(input_tensor, size=(224, 224), mode='bilinear')
        
        # Normalize to [-1, 1] as in training
        input_tensor = (input_tensor - 0.5) / 0.5
        
        input_tensor = input_tensor.to(self.device)
        
        # Extract features using CNN
        with torch.no_grad():
            self.cnn_model.eval()
            _, embedding = self.cnn_model(input_tensor)
            embedding = embedding.cpu().numpy().flatten()
        
        # Ensure embedding is not all zeros
        if np.allclose(embedding, 0):
            print(f"Warning: CNN produced zero embedding. Input shape: {input_tensor.shape}, Input range: [{input_tensor.min():.3f}, {input_tensor.max():.3f}]")
        
        return embedding
    
    def extract_cnn_features_from_segmented(self, 
                                           segmented_iris: np.ndarray,
                                           iris_center: Tuple[int, int],
                                           iris_radius: int) -> np.ndarray:
        """
        Extract CNN features from original segmented iris image
        
        Args:
            segmented_iris: Original segmented iris image
            iris_center: Center of iris
            iris_radius: Radius of iris
            
        Returns:
            embedding: CNN feature embedding
        """
        # Crop iris region
        x, y = iris_center
        crop_size = int(iris_radius * 2.2)
        
        x1 = max(0, x - crop_size // 2)
        y1 = max(0, y - crop_size // 2)
        x2 = min(segmented_iris.shape[1], x + crop_size // 2)
        y2 = min(segmented_iris.shape[0], y + crop_size // 2)
        
        iris_crop = segmented_iris[y1:y2, x1:x2]
        
        # Convert to RGB if needed
        if len(iris_crop.shape) == 2:
            iris_crop = cv2.cvtColor(iris_crop, cv2.COLOR_GRAY2RGB)
        elif len(iris_crop.shape) == 3 and iris_crop.shape[2] == 3:
            iris_crop = cv2.cvtColor(iris_crop, cv2.COLOR_BGR2RGB)
        
        # Prepare tensor
        input_tensor = torch.from_numpy(iris_crop).float().permute(2, 0, 1).unsqueeze(0)
        
        if input_tensor.max() > 1:
            input_tensor = input_tensor / 255.0
        
        # Resize to 224x224 (match training)
        input_tensor = torch.nn.functional.interpolate(input_tensor, size=(224, 224), mode='bilinear')
        
        # Normalize to [-1, 1] (match training)
        input_tensor = (input_tensor - 0.5) / 0.5
        
        input_tensor = input_tensor.to(self.device)
        
        # Extract features
        with torch.no_grad():
            self.cnn_model.eval()
            _, embedding = self.cnn_model(input_tensor)
            embedding = embedding.cpu().numpy().flatten()
        
        return embedding
    
    def extract_all_features(self, 
                           segmented_iris: np.ndarray,
                           iris_center: Tuple[int, int],
                           iris_radius: int) -> dict:
        """
        Extract both Gabor and CNN features from iris image
        
        Args:
            segmented_iris: Segmented iris image
            iris_center: Center of iris
            iris_radius: Radius of iris
            
        Returns:
            features: Dictionary containing all extracted features
        """
        # Step 1: Normalize iris using rubber sheet model
        normalized_iris = IrisNormalization.normalize_iris(
            segmented_iris, iris_center, iris_radius
        )
        
        # Step 2: Extract Gabor-based binary template
        gabor_template = self.extract_gabor_features(normalized_iris)
        
        # Step 3: Extract CNN embedding from original segmented iris
        cnn_embedding = self.extract_cnn_features_from_segmented(segmented_iris, iris_center, iris_radius)
        
        # Step 4: Additional texture features (LBP, statistical moments)
        texture_features = self._extract_texture_features(normalized_iris)
        
        features = {
            'normalized_iris': normalized_iris,
            'gabor_template': gabor_template,
            'cnn_embedding': cnn_embedding,
            'texture_features': texture_features,
            'iris_center': iris_center,
            'iris_radius': iris_radius
        }
        
        return features
    
    def _extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """Extract additional texture features"""
        # Local Binary Pattern (simplified version)
        def lbp(img):
            lbp_img = np.zeros_like(img)
            for i in range(1, img.shape[0]-1):
                for j in range(1, img.shape[1]-1):
                    center = img[i, j]
                    code = 0
                    code |= (img[i-1, j-1] >= center) << 7
                    code |= (img[i-1, j] >= center) << 6
                    code |= (img[i-1, j+1] >= center) << 5
                    code |= (img[i, j+1] >= center) << 4
                    code |= (img[i+1, j+1] >= center) << 3
                    code |= (img[i+1, j] >= center) << 2
                    code |= (img[i+1, j-1] >= center) << 1
                    code |= (img[i, j-1] >= center) << 0
                    lbp_img[i, j] = code
            return lbp_img
        
        # Compute LBP histogram
        lbp_img = lbp(image.astype(np.uint8))
        lbp_hist, _ = np.histogram(lbp_img.flatten(), bins=256, range=(0, 256))
        lbp_hist = lbp_hist.astype(np.float32) / lbp_hist.sum()
        
        # Statistical moments
        moments = [
            np.mean(image),      # Mean
            np.std(image),       # Standard deviation
            ndimage.variance(image),  # Variance
            # Skewness and kurtosis can be added here
        ]
        
        # Combine all texture features
        texture_features = np.concatenate([lbp_hist, moments])
        
        return texture_features

def create_sample_cnn_model():
    """Create and save a sample CNN model for demonstration"""
    model = IrisCNN(input_channels=1, embedding_dim=512)
    
    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    
    # Save model
    torch.save(model.state_dict(), 'iris_cnn_model.pth')
    print("Sample CNN model created and saved as 'iris_cnn_model.pth'")
    print("Note: This is an untrained model. For production use, train on iris recognition dataset.")

if __name__ == "__main__":
    # Create sample CNN model
    create_sample_cnn_model()
    
    # Test feature extraction with sample data
    print("\nTo test feature extraction:")
    print("1. Use IrisFeatureExtractor class with segmented iris images")
    print("2. The extractor will return both Gabor templates and CNN embeddings")
    print("3. For production use, train models on labeled iris dataset")