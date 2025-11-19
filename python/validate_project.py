#!/usr/bin/env python3
"""
Project Validation Script
Check if all components are working correctly
"""

import os
import sys
import torch
import cv2
import numpy as np
import json
from pathlib import Path

def check_dependencies():
    """Check if all required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'cv2', 'numpy', 'scipy', 
        'matplotlib', 'PIL', 'tqdm', 'albumentations'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            missing.append(package)
            print(f"  ✗ {package} - MISSING")
    
    return len(missing) == 0

def check_config():
    """Check configuration file"""
    print("\n🔍 Checking configuration...")
    
    if not os.path.exists('config.json'):
        print("  ✗ config.json not found")
        return False
    
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
        print("  ✓ config.json loaded successfully")
        
        # Check key sections
        required_sections = ['segmentation', 'feature_extraction', 'matching', 'system']
        for section in required_sections:
            if section in config:
                print(f"  ✓ {section} section found")
            else:
                print(f"  ✗ {section} section missing")
                return False
        
        return True
    except Exception as e:
        print(f"  ✗ Error loading config: {e}")
        return False

def check_modules():
    """Check if custom modules can be imported"""
    print("\n🔍 Checking custom modules...")
    
    modules = [
        'iris_segmentation',
        'feature_extraction', 
        'matching',
        'utils'
    ]
    
    all_good = True
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}.py")
        except Exception as e:
            print(f"  ✗ {module}.py - Error: {e}")
            all_good = False
    
    return all_good

def check_trained_model():
    """Check if trained CNN model exists and can be loaded"""
    print("\n🔍 Checking trained CNN model...")
    
    # Get model path from config
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
        model_path = config['feature_extraction'].get('cnn_model_path')
    except:
        model_path = None
    
    if not model_path:
        print("  ⚠ No CNN model path specified in config")
        return True  # Not critical if no path specified
    
    if not os.path.exists(model_path):
        print(f"  ✗ {model_path} not found")
        return False
    
    try:
        from feature_extraction import IrisCNN
        
        # Try to load the model
        model = IrisCNN(in_channels=3, num_classes=46, embedding_dim=512)
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"  ✓ {model_path} loaded successfully")
        
        # Test forward pass
        test_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            logits, embeddings = model(test_input)
        print(f"  ✓ Model forward pass works (embedding dim: {embeddings.shape[1]})")
        
        return True
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        return False

def check_directories():
    """Check if required directories exist"""
    print("\n🔍 Checking directory structure...")
    
    required_dirs = ['models', 'database', 'results', 'temp']
    all_good = True
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"  ✓ {dir_name}/ directory exists")
        else:
            print(f"  ✗ {dir_name}/ directory missing")
            all_good = False
    
    return all_good

def test_system_initialization():
    """Test if the main system can be initialized"""
    print("\n🔍 Testing system initialization...")
    
    try:
        from main import IrisRecognitionSystem
        
        # Try to initialize the system
        system = IrisRecognitionSystem()
        print("  ✓ IrisRecognitionSystem initialized successfully")
        
        # Check if models are loaded
        if hasattr(system, 'feature_extractor') and system.feature_extractor:
            print("  ✓ Feature extractor loaded")
        else:
            print("  ✗ Feature extractor not loaded")
            return False
            
        if hasattr(system, 'matcher') and system.matcher:
            print("  ✓ Matcher loaded")
        else:
            print("  ✗ Matcher not loaded")
            return False
        
        return True
    except Exception as e:
        print(f"  ✗ System initialization failed: {e}")
        return False

def test_sample_processing():
    """Test processing a sample image if available"""
    print("\n🔍 Testing sample image processing...")
    
    sample_files = ['sample_iris.jpg', 'sample.bmp']
    sample_path = None
    
    for sample in sample_files:
        if os.path.exists(sample):
            sample_path = sample
            break
    
    if not sample_path:
        print("  ⚠ No sample image found (sample_iris.jpg or sample.bmp)")
        return True  # Not critical
    
    try:
        from main import IrisRecognitionSystem
        
        system = IrisRecognitionSystem()
        result = system.process_single_image(sample_path, visualize=False, save_results=False)
        
        print(f"  ✓ Successfully processed {sample_path}")
        print(f"  ✓ Features extracted: Gabor({len(result['features']['gabor_template'])}), "
              f"CNN({len(result['features']['cnn_embedding'])}), "
              f"Texture({len(result['features']['texture_features'])})")
        
        return True
    except Exception as e:
        print(f"  ✗ Sample processing failed: {e}")
        return False

def main():
    """Run all validation checks"""
    print("=" * 60)
    print("PROJECT VALIDATION REPORT")
    print("=" * 60)
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Configuration", check_config),
        ("Custom Modules", check_modules),
        ("Trained CNN Model", check_trained_model),
        ("Directory Structure", check_directories),
        ("System Initialization", test_system_initialization),
        ("Sample Processing", test_sample_processing)
    ]
    
    results = {}
    for name, check_func in checks:
        results[name] = check_func()
    
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(checks)
    
    for name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{name:<25} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 All checks passed! Your project is ready to use.")
    else:
        print("⚠ Some issues found. Please fix the failing checks.")
        
    print("\n" + "=" * 60)
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)