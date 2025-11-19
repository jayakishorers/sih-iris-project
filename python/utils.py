import cv2
import numpy as np
import os
from typing import List, Tuple, Optional, Dict
import matplotlib.pyplot as plt
from PIL import Image
import json

class ImagePreprocessor:
    """Utility class for image preprocessing operations"""
    
    @staticmethod
    def enhance_image_quality(image: np.ndarray) -> np.ndarray:
        """
        Enhance image quality using various preprocessing techniques
        
        Args:
            image: Input image
            
        Returns:
            enhanced_image: Processed image with improved quality
        """
        # Convert to grayscale if color
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Gaussian blur to reduce noise
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        # Sharpen the image
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        return sharpened
    
    @staticmethod
    def remove_reflections(image: np.ndarray) -> np.ndarray:
        """
        Remove specular reflections from iris images
        
        Args:
            image: Input iris image
            
        Returns:
            processed_image: Image with reflections removed
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Detect bright spots (reflections) using threshold
        _, reflection_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        # Dilate the mask to cover reflection boundaries
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        reflection_mask = cv2.dilate(reflection_mask, kernel, iterations=1)
        
        # Inpaint reflections using surrounding pixels
        result = cv2.inpaint(gray, reflection_mask, 3, cv2.INPAINT_TELEA)
        
        return result
    
    @staticmethod
    def normalize_illumination(image: np.ndarray) -> np.ndarray:
        """
        Normalize illumination across the image
        
        Args:
            image: Input image
            
        Returns:
            normalized_image: Image with normalized illumination
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create background model using morphological opening
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # Subtract background and normalize
        normalized = cv2.subtract(image, background)
        normalized = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)
        
        return normalized

class DatasetLoader:
    """Utility class for loading and managing iris datasets"""
    
    def __init__(self, dataset_path: str):
        """
        Initialize dataset loader
        
        Args:
            dataset_path: Path to iris dataset directory
        """
        self.dataset_path = dataset_path
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    def load_dataset(self, max_images_per_user: Optional[int] = None) -> Dict[str, List[str]]:
        """
        Load dataset organized by user folders
        
        Args:
            max_images_per_user: Maximum number of images to load per user
            
        Returns:
            dataset: Dictionary mapping user_id to list of image paths
        """
        dataset = {}
        
        if not os.path.exists(self.dataset_path):
            print(f"Dataset path {self.dataset_path} does not exist")
            return dataset
        
        # Iterate through user directories
        for user_dir in os.listdir(self.dataset_path):
            user_path = os.path.join(self.dataset_path, user_dir)
            
            if os.path.isdir(user_path):
                image_paths = []
                
                # Check for images in subdirectories (L, R) or directly
                for root, dirs, files in os.walk(user_path):
                    for filename in files:
                        file_ext = os.path.splitext(filename)[1].lower()
                        if file_ext in self.supported_formats:
                            image_paths.append(os.path.join(root, filename))
                
                # Limit number of images if specified
                if max_images_per_user and len(image_paths) > max_images_per_user:
                    image_paths = image_paths[:max_images_per_user]
                
                if image_paths:
                    dataset[user_dir] = image_paths
        
        print(f"Loaded dataset with {len(dataset)} users and {sum(len(paths) for paths in dataset.values())} images")
        return dataset
    
    def get_dataset_statistics(self) -> Dict:
        """Get statistics about the dataset"""
        dataset = self.load_dataset()
        
        if not dataset:
            return {'error': 'No dataset found'}
        
        total_users = len(dataset)
        total_images = sum(len(paths) for paths in dataset.values())
        images_per_user = [len(paths) for paths in dataset.values()]
        
        stats = {
            'total_users': total_users,
            'total_images': total_images,
            'avg_images_per_user': np.mean(images_per_user),
            'min_images_per_user': np.min(images_per_user),
            'max_images_per_user': np.max(images_per_user),
            'users': list(dataset.keys())
        }
        
        return stats

class VisualizationTools:
    """Utility class for visualization and result display"""
    
    @staticmethod
    def display_segmentation_results(original_image: np.ndarray,
                                   binary_mask: np.ndarray,
                                   segmented_iris: np.ndarray,
                                   center: Tuple[int, int],
                                   radius: int,
                                   save_path: Optional[str] = None):
        """
        Display iris segmentation results
        
        Args:
            original_image: Original eye image
            binary_mask: Binary iris mask
            segmented_iris: Segmented iris region
            center: Iris center coordinates
            radius: Iris radius
            save_path: Path to save the visualization
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image with iris circle overlay
        axes[0].imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None)
        circle = plt.Circle(center, radius, fill=False, color='red', linewidth=2)
        axes[0].add_patch(circle)
        axes[0].set_title('Original Image with Iris Boundary')
        axes[0].axis('off')
        
        # Binary mask
        axes[1].imshow(binary_mask, cmap='gray')
        axes[1].set_title('Binary Iris Mask')
        axes[1].axis('off')
        
        # Segmented iris
        axes[2].imshow(segmented_iris, cmap='gray' if len(segmented_iris.shape) == 2 else None)
        axes[2].set_title('Segmented Iris')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def display_matching_results(query_image: np.ndarray,
                               matches: List[Tuple[str, float, Dict]],
                               database_images: Dict[str, str] = None,
                               top_k: int = 3,
                               save_path: Optional[str] = None):
        """
        Display iris matching results
        
        Args:
            query_image: Query iris image
            matches: List of matching results
            database_images: Dictionary mapping user_id to image path
            top_k: Number of top matches to display
            save_path: Path to save the visualization
        """
        n_matches = min(top_k, len(matches))
        fig, axes = plt.subplots(1, n_matches + 1, figsize=(5 * (n_matches + 1), 5))
        
        if n_matches == 0:
            axes = [axes]
        
        # Display query image
        axes[0].imshow(query_image, cmap='gray' if len(query_image.shape) == 2 else None)
        axes[0].set_title('Query Image')
        axes[0].axis('off')
        
        # Display top matches
        for i, (user_id, score, details) in enumerate(matches[:n_matches]):
            if database_images and user_id in database_images:
                # Load and display database image
                db_image = cv2.imread(database_images[user_id])
                if db_image is not None:
                    if len(db_image.shape) == 3:
                        db_image = cv2.cvtColor(db_image, cv2.COLOR_BGR2RGB)
                    axes[i + 1].imshow(db_image, cmap='gray' if len(db_image.shape) == 2 else None)
                else:
                    # Create placeholder if image not found
                    axes[i + 1].text(0.5, 0.5, 'Image\nNot Found', 
                                    ha='center', va='center', transform=axes[i + 1].transAxes)
            else:
                # Create placeholder
                axes[i + 1].text(0.5, 0.5, f'User: {user_id}', 
                                ha='center', va='center', transform=axes[i + 1].transAxes)
            
            axes[i + 1].set_title(f'Match {i+1}: {user_id}\nScore: {score:.3f}')
            axes[i + 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_performance_metrics(evaluation_results: Dict, save_path: Optional[str] = None):
        """
        Plot performance metrics (ROC curve, FAR/FRR vs threshold)
        
        Args:
            evaluation_results: Results from matching evaluation
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        thresholds = evaluation_results['thresholds']
        far_rates = evaluation_results['far_rates']
        frr_rates = evaluation_results['frr_rates']
        
        # FAR/FRR vs Threshold
        ax1.plot(thresholds, far_rates, 'r-', label='FAR (False Accept Rate)', linewidth=2)
        ax1.plot(thresholds, frr_rates, 'b-', label='FRR (False Reject Rate)', linewidth=2)
        ax1.axvline(x=evaluation_results['eer_threshold'], color='g', linestyle='--', 
                   label=f'EER Threshold: {evaluation_results["eer_threshold"]:.3f}')
        ax1.set_xlabel('Threshold')
        ax1.set_ylabel('Error Rate')
        ax1.set_title('FAR/FRR vs Threshold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # ROC Curve (1-FRR vs FAR)
        tpr = 1 - np.array(frr_rates)  # True Positive Rate
        fpr = np.array(far_rates)      # False Positive Rate
        
        ax2.plot(fpr, tpr, 'b-', linewidth=2, label='ROC Curve')
        ax2.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
        ax2.set_xlabel('False Positive Rate (FAR)')
        ax2.set_ylabel('True Positive Rate (1-FRR)')
        ax2.set_title('ROC Curve')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add EER point
        eer_idx = np.argmin(np.abs(np.array(far_rates) - np.array(frr_rates)))
        ax2.plot(far_rates[eer_idx], tpr[eer_idx], 'go', markersize=8, 
                label=f'EER: {evaluation_results["eer"]:.3f}')
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

class FileManager:
    """Utility class for file operations"""
    
    @staticmethod
    def create_directory_structure(base_path: str):
        """Create directory structure for iris recognition system"""
        directories = [
            'dataset',
            'models',
            'results',
            'database',
            'logs',
            'temp'
        ]
        
        for directory in directories:
            dir_path = os.path.join(base_path, directory)
            os.makedirs(dir_path, exist_ok=True)
        
        print(f"Directory structure created in {base_path}")
    
    @staticmethod
    def save_configuration(config: Dict, config_path: str = "config.json"):
        """Save system configuration to JSON file"""
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Configuration saved to {config_path}")
    
    @staticmethod
    def load_configuration(config_path: str = "config.json") -> Dict:
        """Load system configuration from JSON file"""
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"Configuration loaded from {config_path}")
            return config
        else:
            # Return default configuration
            default_config = {
                "segmentation": {
                    "model_type": "unet",
                    "threshold": 0.5,
                    "use_traditional_fallback": True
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
            FileManager.save_configuration(default_config, config_path)
            return default_config

def create_sample_dataset_structure(base_path: str = "sample_dataset"):
    """Create sample dataset structure for testing"""
    os.makedirs(base_path, exist_ok=True)
    
    # Create sample user directories
    sample_users = ['user_001', 'user_002', 'user_003', 'user_004', 'user_005']
    
    for user in sample_users:
        user_dir = os.path.join(base_path, user)
        os.makedirs(user_dir, exist_ok=True)
    
    print(f"Sample dataset structure created in {base_path}")
    print("Add iris images to user directories to test the system")

if __name__ == "__main__":
    # Create directory structure and sample dataset
    FileManager.create_directory_structure(".")
    create_sample_dataset_structure()
    
    # Load/create configuration
    config = FileManager.load_configuration()
    
    print("\nUtilities initialized successfully!")
    print("\nKey utilities available:")
    print("1. ImagePreprocessor - Image enhancement and preprocessing")
    print("2. DatasetLoader - Load and manage iris datasets")
    print("3. VisualizationTools - Display results and performance metrics")
    print("4. FileManager - Configuration and file management")