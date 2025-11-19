#!/usr/bin/env python3
"""
Comprehensive Iris Recognition System
=====================================

A complete iris recognition system using modern AI techniques including:
- Deep learning iris segmentation (U-Net)
- Multi-modal feature extraction (Gabor filters + CNN embeddings)
- Advanced matching with multiple similarity metrics
- Real-time processing capabilities
- Comprehensive visualization and evaluation tools

Author: AI Assistant
Date: 2025
"""

import cv2
import numpy as np
import torch
import os
import argparse
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Set fixed seeds for reproducible results
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# Import custom modules
from iris_segmentation import IrisSegmentationModel
from feature_extraction import IrisFeatureExtractor, IrisNormalization
from matching import IrisMatcher, MatchingEvaluator
from utils import ImagePreprocessor, DatasetLoader, VisualizationTools, FileManager

class IrisRecognitionSystem:
    """Complete iris recognition system integrating all components"""
    
    def __init__(self, config_path: str = "config.json"):
        """
        Initialize the iris recognition system
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = FileManager.load_configuration(config_path)
        
        # Initialize components
        self.device = self._get_device()
        self.preprocessor = ImagePreprocessor()
        self.segmentation_model = None
        self.feature_extractor = None
        self.matcher = None
        
        # Initialize models
        self._initialize_models()
        
        # Create directories
        FileManager.create_directory_structure(".")
        
        print("Iris Recognition System initialized successfully!")
        self._print_system_info()
    
    def _get_device(self) -> str:
        """Determine the best available computing device"""
        if self.config['system']['device'] == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            else:
                return 'cpu'
        return self.config['system']['device']
    
    def _initialize_models(self):
        """Initialize all AI models"""
        print("Initializing AI models...")
        
        # Initialize segmentation model
        segmentation_model_path = os.path.join('models', 'iris_unet_model.pth')
        self.segmentation_model = IrisSegmentationModel(
            model_path=segmentation_model_path if os.path.exists(segmentation_model_path) else None,
            device=self.device
        )
        
        # Initialize feature extractor
        cnn_model_path = self.config['feature_extraction'].get('cnn_model_path')
        if cnn_model_path and not os.path.exists(cnn_model_path):
            cnn_model_path = None
        self.feature_extractor = IrisFeatureExtractor(
            device=self.device,
            cnn_model_path=cnn_model_path
        )
        
        # Initialize matcher
        database_path = os.path.join('database', 'iris_database.pkl')
        self.matcher = IrisMatcher(database_path=database_path)
        
        print("All models initialized successfully!")
    
    def _print_system_info(self):
        """Print system information"""
        print("\n" + "="*60)
        print("IRIS RECOGNITION SYSTEM - SYSTEM INFORMATION")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"Database entries: {len(self.matcher.database)}")
        print("="*60)
    
    def process_single_image(self, 
                           image_path: str,
                           visualize: bool = True,
                           save_results: bool = True) -> Dict:
        """
        Process a single iris image through the complete pipeline
        
        Args:
            image_path: Path to iris image
            visualize: Whether to display results
            save_results: Whether to save processed results
            
        Returns:
            results: Dictionary containing all processing results
        """
        print(f"\nProcessing image: {image_path}")
        
        # Step 1: Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image from {image_path}")
        
        # Enhance image quality
        enhanced_image = self.preprocessor.enhance_image_quality(image)
        enhanced_image = self.preprocessor.remove_reflections(enhanced_image)
        enhanced_image = self.preprocessor.normalize_illumination(enhanced_image)
        
        # Step 2: Iris segmentation (using traditional methods by default)
        binary_mask, segmented_iris = self.segmentation_model.segment_iris(
            enhanced_image, threshold=self.config['segmentation']['threshold']
        )
        iris_center, iris_radius = self.segmentation_model.find_iris_center_and_radius(binary_mask)
        segmentation_method = "Traditional CV" if self.segmentation_model.use_traditional else "U-Net"
        
        # Step 3: Feature extraction
        features = self.feature_extractor.extract_all_features(
            segmented_iris, iris_center, iris_radius
        )
        
        # Step 4: Create results dictionary
        results = {
            'image_path': image_path,
            'original_image': image,
            'enhanced_image': enhanced_image,
            'binary_mask': binary_mask,
            'segmented_iris': segmented_iris,
            'iris_center': iris_center,
            'iris_radius': iris_radius,
            'features': features,
            'segmentation_method': segmentation_method,
            'processing_timestamp': datetime.now().isoformat()
        }
        
        # Step 5: Visualization
        if visualize:
            self._visualize_processing_results(results)
        
        # Step 6: Save results
        if save_results:
            self._save_processing_results(results)
        
        print(f"Processing completed successfully using {segmentation_method}")
        return results
    
    def enroll_user(self, 
                   user_id: str,
                   image_paths: List[str],
                   metadata: Optional[Dict] = None) -> bool:
        """
        Enroll a new user in the database
        
        Args:
            user_id: Unique identifier for the user
            image_paths: List of iris image paths for the user
            metadata: Additional metadata about the user
            
        Returns:
            success: Whether enrollment was successful
        """
        print(f"\nEnrolling user: {user_id}")
        print(f"Processing {len(image_paths)} images...")
        
        successful_enrollments = 0
        
        for i, image_path in enumerate(image_paths):
            try:
                # Process image
                results = self.process_single_image(
                    image_path, visualize=False, save_results=False
                )
                
                # Add to database
                enrollment_metadata = {
                    'enrollment_image': image_path,
                    'image_index': i,
                    'user_metadata': metadata or {},
                    'enrollment_timestamp': datetime.now().isoformat()
                }
                
                self.matcher.add_iris_to_database(
                    user_id, results['features'], enrollment_metadata
                )
                
                successful_enrollments += 1
                print(f"  [+] Enrolled image {i+1}/{len(image_paths)}")
                
            except Exception as e:
                print(f"  [-] Failed to enroll image {i+1}: {e}")
        
        success = successful_enrollments > 0
        
        if success:
            print(f"User {user_id} enrolled successfully with {successful_enrollments} templates")
        else:
            print(f"Failed to enroll user {user_id}")
        
        return success
    
    def identify_iris(self, 
                     image_path: str,
                     visualize: bool = True) -> Dict:
        """
        Identify iris from image
        
        Args:
            image_path: Path to query iris image
            visualize: Whether to display matching results
            
        Returns:
            identification_result: Dictionary containing identification results
        """
        print(f"\nIdentifying iris from: {image_path}")
        
        # Process query image
        query_results = self.process_single_image(
            image_path, visualize=False, save_results=False
        )
        
        # Perform identification
        identification_result = self.matcher.identify_iris(
            query_results['features'],
            threshold=self.config['matching']['identification_threshold'],
            top_k=5
        )
        
        # Add query information to results
        identification_result['query_image'] = query_results['original_image']
        identification_result['query_path'] = image_path
        identification_result['query_features'] = query_results['features']
        
        # Display results
        if identification_result['identified']:
            best_match = identification_result['best_match']
            print(f"[+] Iris identified as: {best_match[0]}")
            print(f"  Confidence score: {best_match[1]:.3f}")
            print(f"  Match details: Gabor={best_match[2]['gabor_score']:.3f}, "
                  f"CNN={best_match[2]['cnn_score']:.3f}, "
                  f"Texture={best_match[2]['texture_score']:.3f}")
        else:
            print("[-] No matching iris found in database")
        
        # Visualization
        if visualize:
            self._visualize_identification_results(identification_result)
        
        return identification_result
    
    def verify_iris(self, 
                   image_path: str,
                   claimed_user_id: str,
                   visualize: bool = True) -> Dict:
        """
        Verify if iris belongs to claimed user
        
        Args:
            image_path: Path to query iris image
            claimed_user_id: Claimed user identity
            visualize: Whether to display verification results
            
        Returns:
            verification_result: Dictionary containing verification results
        """
        print(f"\nVerifying iris from: {image_path}")
        print(f"Claimed identity: {claimed_user_id}")
        
        # Process query image
        query_results = self.process_single_image(
            image_path, visualize=False, save_results=False
        )
        
        # Perform verification
        verification_result = self.matcher.verify_iris(
            query_results['features'],
            claimed_user_id,
            threshold=self.config['matching']['verification_threshold']
        )
        
        # Add query information to results
        verification_result['query_image'] = query_results['original_image']
        verification_result['query_path'] = image_path
        
        # Display results
        if verification_result['verified']:
            print(f"[+] Identity verified for user: {claimed_user_id}")
            print(f"  Verification score: {verification_result['score']:.3f}")
        else:
            print(f"[-] Identity verification failed for user: {claimed_user_id}")
            print(f"  Score: {verification_result['score']:.3f} "
                  f"(threshold: {verification_result['threshold_used']:.3f})")
            if 'reason' in verification_result:
                print(f"  Reason: {verification_result['reason']}")
        
        # Visualization
        if visualize:
            self._visualize_verification_results(verification_result)
        
        return verification_result
    
    def load_dataset_and_enroll(self, 
                              dataset_path: str,
                              max_images_per_user: int = 3) -> bool:
        """
        Load dataset and enroll all users
        
        Args:
            dataset_path: Path to dataset directory
            max_images_per_user: Maximum images to use per user for enrollment
            
        Returns:
            success: Whether dataset loading was successful
        """
        print(f"\nLoading dataset from: {dataset_path}")
        
        # Load dataset
        dataset_loader = DatasetLoader(dataset_path)
        dataset = dataset_loader.load_dataset(max_images_per_user)
        
        if not dataset:
            print("No dataset found or dataset is empty")
            return False
        
        # Display dataset statistics
        stats = dataset_loader.get_dataset_statistics()
        print(f"Dataset contains {stats['total_users']} users and {stats['total_images']} images")
        
        # Enroll users
        successful_enrollments = 0
        total_users = len(dataset)
        
        for user_id, image_paths in dataset.items():
            print(f"\nEnrolling user {successful_enrollments + 1}/{total_users}: {user_id}")
            
            if self.enroll_user(user_id, image_paths):
                successful_enrollments += 1
        
        print(f"\nDataset loading completed!")
        print(f"Successfully enrolled {successful_enrollments}/{total_users} users")
        
        return successful_enrollments > 0
    
    def run_real_time_recognition(self, camera_id: int = 0):
        """
        Run real-time iris recognition using webcam
        
        Args:
            camera_id: Camera device ID
        """
        print(f"\nStarting real-time iris recognition...")
        print("Press 'q' to quit, 's' to save current frame, 'space' to identify")
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Cannot open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            frame_count += 1
            
            # Display frame
            display_frame = frame.copy()
            
            # Add instructions
            cv2.putText(display_frame, "Press SPACE to identify iris", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 's' to save frame", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 'q' to quit", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Real-time Iris Recognition', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"temp/captured_frame_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Frame saved as {filename}")
            elif key == ord(' '):
                # Identify iris in current frame
                print(f"\nProcessing frame {frame_count}...")
                
                try:
                    # Save temporary frame
                    temp_path = "temp/temp_frame.jpg"
                    cv2.imwrite(temp_path, frame)
                    
                    # Process frame
                    identification_result = self.identify_iris(temp_path, visualize=True)
                    
                    # Remove temporary file
                    os.remove(temp_path)
                    
                except Exception as e:
                    print(f"Error processing frame: {e}")
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Real-time recognition stopped")
    
    def evaluate_system_performance(self, 
                                  test_dataset_path: str,
                                  output_path: str = "results/performance_evaluation.json") -> Dict:
        """
        Evaluate system performance on test dataset
        
        Args:
            test_dataset_path: Path to test dataset
            output_path: Path to save evaluation results
            
        Returns:
            evaluation_results: Dictionary containing performance metrics
        """
        print(f"\nEvaluating system performance on: {test_dataset_path}")
        
        # Load test dataset
        test_loader = DatasetLoader(test_dataset_path)
        test_dataset = test_loader.load_dataset(max_images_per_user=2)
        
        if not test_dataset:
            print("No test dataset found")
            return {}
        
        # Extract features for all test images
        print("Extracting features from test images...")
        test_features = []
        test_labels = []
        
        for user_id, image_paths in test_dataset.items():
            for image_path in image_paths:
                try:
                    results = self.process_single_image(
                        image_path, visualize=False, save_results=False
                    )
                    test_features.append(results['features'])
                    test_labels.append(user_id)
                except Exception as e:
                    print(f"Failed to process {image_path}: {e}")
        
        print(f"Extracted features from {len(test_features)} test images")
        
        # Evaluate performance
        evaluator = MatchingEvaluator(self.matcher)
        evaluation_results = evaluator.evaluate_threshold_performance(
            test_features, test_labels
        )
        
        # Add system information
        evaluation_results['system_info'] = {
            'test_images': len(test_features),
            'unique_users': len(set(test_labels)),
            'database_users': len(self.matcher.database),
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        # Save results
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        
        # Display results
        print(f"\nPerformance Evaluation Results:")
        print(f"Equal Error Rate (EER): {evaluation_results['eer']:.3f}")
        print(f"EER Threshold: {evaluation_results['eer_threshold']:.3f}")
        print(f"Best Accuracy: {max(evaluation_results['accuracies']):.3f}")
        
        # Plot results
        VisualizationTools.plot_performance_metrics(
            evaluation_results, save_path="results/performance_plot.png"
        )
        
        print(f"Evaluation results saved to {output_path}")
        
        return evaluation_results
    
    def _visualize_processing_results(self, results: Dict):
        """Visualize image processing results"""
        VisualizationTools.display_segmentation_results(
            results['original_image'],
            results['binary_mask'],
            results['segmented_iris'],
            results['iris_center'],
            results['iris_radius'],
            save_path=f"results/segmentation_{datetime.now().strftime('%H%M%S')}.png"
        )
    
    def _visualize_identification_results(self, identification_result: Dict):
        """Visualize identification results"""
        if identification_result['identified']:
            matches = identification_result['top_matches']
            VisualizationTools.display_matching_results(
                identification_result['query_image'],
                matches,
                save_path=f"results/identification_{datetime.now().strftime('%H%M%S')}.png"
            )
    
    def _visualize_verification_results(self, verification_result: Dict):
        """Visualize verification results"""
        print(f"Verification visualization: {verification_result['verified']}")
        # Additional visualization can be added here
    
    def _save_processing_results(self, results: Dict):
        """Save processing results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save images
        cv2.imwrite(f"results/enhanced_{timestamp}.jpg", results['enhanced_image'])
        cv2.imwrite(f"results/mask_{timestamp}.jpg", results['binary_mask'] * 255)
        cv2.imwrite(f"results/segmented_{timestamp}.jpg", results['segmented_iris'])
        
        # Save feature information (metadata only, not the large arrays)
        metadata = {
            'image_path': results['image_path'],
            'iris_center': results['iris_center'],
            'iris_radius': results['iris_radius'],
            'segmentation_method': results['segmentation_method'],
            'processing_timestamp': results['processing_timestamp'],
            'feature_dimensions': {
                'gabor_template_size': len(results['features']['gabor_template']),
                'cnn_embedding_size': len(results['features']['cnn_embedding']),
                'texture_features_size': len(results['features']['texture_features'])
            }
        }
        
        with open(f"results/metadata_{timestamp}.json", 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

def create_sample_models():
    """Create sample models if they don't exist"""
    from iris_segmentation import create_sample_model
    from feature_extraction import create_sample_cnn_model
    
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # Create U-Net model
    unet_path = os.path.join(models_dir, "iris_unet_model.pth")
    if not os.path.exists(unet_path):
        print("Creating sample U-Net model...")
        create_sample_model()
        # Move to models directory
        if os.path.exists("iris_unet_model.pth"):
            os.rename("iris_unet_model.pth", unet_path)
    
    # Create CNN model
    cnn_path = os.path.join(models_dir, "iris_cnn_model.pth")
    if not os.path.exists(cnn_path):
        print("Creating sample CNN model...")
        create_sample_cnn_model()
        # Move to models directory
        if os.path.exists("iris_cnn_model.pth"):
            os.rename("iris_cnn_model.pth", cnn_path)

def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(description="Comprehensive Iris Recognition System")
    parser.add_argument('--mode', choices=['enroll', 'identify', 'verify', 'realtime', 'evaluate', 'demo'],
                       default='demo', help='Operation mode')
    parser.add_argument('--image', type=str, help='Path to iris image')
    parser.add_argument('--user-id', type=str, help='User ID for enrollment/verification')
    parser.add_argument('--dataset', type=str, help='Path to dataset directory')
    parser.add_argument('--config', type=str, default='config.json', help='Configuration file path')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID for real-time mode')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    # Create sample models if needed
    create_sample_models()
    
    # Initialize system
    system = IrisRecognitionSystem(config_path=args.config)
    
    if args.mode == 'demo':
        print("\n" + "="*60)
        print("IRIS RECOGNITION SYSTEM - DEMO MODE")
        print("="*60)
        print("This is a demonstration of the iris recognition system.")
        print("System now uses traditional computer vision methods by default.")
        print("\nCurrent capabilities:")
        print("- Image preprocessing and enhancement")
        print("- Iris segmentation using Hough Circle Detection")
        print("- Multi-modal feature extraction (Gabor + CNN + Texture)")
        print("- Advanced matching with multiple similarity metrics")
        print("- Real-time processing and database operations")
        print("\nU-Net model is available but not used unless trained model exists.")
        print("="*60)
        
        # Demo with sample image if available
        sample_image_path = "sample_iris.jpg"
        if os.path.exists(sample_image_path):
            print(f"Processing demo image: {sample_image_path}")
            system.process_single_image(sample_image_path)
        else:
            print("Place an iris image named 'sample_iris.jpg' in the current directory to see the demo")
    
    elif args.mode == 'enroll':
        if not args.user_id:
            print("Error: --user-id required for enrollment")
            return
        
        if args.dataset:
            # Enroll from dataset directory
            dataset_loader = DatasetLoader(args.dataset)
            dataset = dataset_loader.load_dataset()
            if args.user_id in dataset:
                system.enroll_user(args.user_id, dataset[args.user_id])
            else:
                print(f"User {args.user_id} not found in dataset")
        elif args.image:
            # Enroll single image
            system.enroll_user(args.user_id, [args.image])
        else:
            print("Error: --dataset or --image required for enrollment")
    
    elif args.mode == 'identify':
        if not args.image:
            print("Error: --image required for identification")
            return
        
        result = system.identify_iris(args.image, visualize=not args.no_viz)
        print(f"Identification result: {result['identified']}")
    
    elif args.mode == 'verify':
        if not args.image or not args.user_id:
            print("Error: --image and --user-id required for verification")
            return
        
        result = system.verify_iris(args.image, args.user_id, visualize=not args.no_viz)
        print(f"Verification result: {result['verified']}")
    
    elif args.mode == 'realtime':
        system.run_real_time_recognition(camera_id=args.camera)
    
    elif args.mode == 'evaluate':
        if not args.dataset:
            print("Error: --dataset required for evaluation")
            return
        
        system.evaluate_system_performance(args.dataset)
    
    # Display database statistics
    stats = system.matcher.get_database_statistics()
    print(f"\nDatabase Statistics:")
    print(f"Total users: {stats['total_users']}")
    print(f"Total templates: {stats['total_templates']}")

if __name__ == "__main__":
    main()