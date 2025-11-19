import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import os
from typing import Tuple, Optional
import torchvision.transforms as transforms

class UNetBlock(nn.Module):
    """Basic U-Net convolutional block"""
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super(UNetBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))
        return x

class IrisUNet(nn.Module):
    """U-Net architecture for iris segmentation"""
    def __init__(self, n_channels: int = 3, n_classes: int = 1):
        super(IrisUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        # Encoder (downsampling path)
        self.enc1 = UNetBlock(n_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = UNetBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = UNetBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = UNetBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = UNetBlock(512, 1024, dropout=0.5)
        
        # Decoder (upsampling path)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = UNetBlock(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = UNetBlock(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = UNetBlock(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = UNetBlock(128, 64)
        
        # Final layer
        self.final_conv = nn.Conv2d(64, n_classes, 1)
        
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([e4, self.upconv4(b)], dim=1))
        d3 = self.dec3(torch.cat([e3, self.upconv3(d4)], dim=1))
        d2 = self.dec2(torch.cat([e2, self.upconv2(d3)], dim=1))
        d1 = self.dec1(torch.cat([e1, self.upconv1(d2)], dim=1))
        
        # Final output
        output = torch.sigmoid(self.final_conv(d1))
        return output

class IrisSegmentationModel:
    """Complete iris segmentation pipeline using traditional CV methods"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        # Keep U-Net model available but don't use it by default
        self.model = IrisUNet(n_channels=3, n_classes=1).to(self.device)
        self.use_traditional = True  # Use traditional methods by default
        
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"U-Net model loaded from {model_path}")
                self.use_traditional = False  # Use U-Net if model is available
            except:
                print("Using traditional segmentation methods")
        else:
            print("Using traditional segmentation methods")
        
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for U-Net input"""
        # Ensure image is 3-channel
        if len(image.shape) == 3 and image.shape[2] == 3:
            # RGB image
            processed = self.transform(image)
        else:
            # Convert grayscale to RGB
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            processed = self.transform(image)
            
        return processed.unsqueeze(0).to(self.device)
    
    def segment_iris(self, image: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment iris from eye image using traditional CV methods
        
        Args:
            image: Input eye image (BGR or grayscale)
            threshold: Threshold for binary mask (unused in traditional method)
            
        Returns:
            binary_mask: Binary iris mask
            segmented_iris: Segmented iris region
        """
        if self.use_traditional:
            # Use traditional Hough circle detection
            binary_mask, center, radius = TraditionalIrisSegmentation.segment_iris_traditional(image)
        else:
            # Use U-Net if available
            original_shape = image.shape[:2]
            input_tensor = self.preprocess_image(image)
            
            with torch.no_grad():
                output = self.model(input_tensor)
                mask = output.squeeze().cpu().numpy()
            
            mask = cv2.resize(mask, (original_shape[1], original_shape[0]))
            binary_mask = (mask > threshold).astype(np.uint8)
            binary_mask = self.post_process_mask(binary_mask)
        
        # Extract segmented iris
        if len(image.shape) == 3:
            segmented_iris = cv2.bitwise_and(image, image, mask=binary_mask)
        else:
            segmented_iris = cv2.bitwise_and(image, image, mask=binary_mask)
            
        return binary_mask, segmented_iris
    
    def post_process_mask(self, mask: np.ndarray) -> np.ndarray:
        """Post-process binary mask to improve segmentation quality"""
        # Remove small noise using morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Fill holes
        mask_filled = mask.copy()
        h, w = mask.shape[:2]
        flood_mask = np.zeros((h+2, w+2), np.uint8)
        cv2.floodFill(mask_filled, flood_mask, (0, 0), 255)
        mask_filled_inv = cv2.bitwise_not(mask_filled)
        mask = mask | mask_filled_inv
        
        return mask
    
    def find_iris_center_and_radius(self, binary_mask: np.ndarray) -> Tuple[Tuple[int, int], int]:
        """
        Find iris center and radius using contour analysis
        
        Returns:
            center: (x, y) coordinates of iris center
            radius: Estimated iris radius
        """
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            # Default values if no contours found
            h, w = binary_mask.shape
            return (w//2, h//2), min(w, h)//4
        
        # Find largest contour (assumed to be iris)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Fit circle to contour
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)
        
        return center, radius

def create_sample_model():
    """Create and save a sample U-Net model for demonstration"""
    model = IrisUNet(n_channels=3, n_classes=1)
    
    # Initialize weights using He initialization for better convergence
    def init_weights(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    
    # Save model
    torch.save(model.state_dict(), 'iris_unet_model.pth')
    print("Sample U-Net model created and saved as 'iris_unet_model.pth'")
    print("Note: This is an untrained model. For production use, train on iris segmentation dataset.")
    
    return model

class TraditionalIrisSegmentation:
    """Traditional iris segmentation using circular Hough transform"""
    
    @staticmethod
    def segment_iris_traditional(image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int], int]:
        """
        Traditional iris segmentation using Hough circles
        
        Args:
            image: Input eye image
            
        Returns:
            binary_mask: Binary iris mask
            center: Iris center coordinates
            radius: Iris radius
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Detect iris (outer boundary)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=gray.shape[0]//2,
            param1=50,
            param2=30,
            minRadius=50,
            maxRadius=min(gray.shape)//2
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            # Get the best circle (largest radius)
            best_circle = circles[np.argmax(circles[:, 2])]
            x, y, r = best_circle
            
            # Create iris mask
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (x, y), r, 255, -1)
            
            # Detect and remove pupil
            roi = gray[max(0, y-r):min(gray.shape[0], y+r), 
                      max(0, x-r):min(gray.shape[1], x+r)]
            
            pupil_circles = cv2.HoughCircles(
                roi,
                cv2.HOUGH_GRADIENT,
                dp=1,
                minDist=roi.shape[0]//4,
                param1=50,
                param2=20,
                minRadius=10,
                maxRadius=r//2
            )
            
            if pupil_circles is not None:
                pupil_circles = np.round(pupil_circles[0, :]).astype("int")
                px, py, pr = pupil_circles[0]
                # Adjust coordinates to original image
                px += max(0, x-r)
                py += max(0, y-r)
                # Remove pupil from mask
                cv2.circle(mask, (px, py), pr, 0, -1)
            
            return mask, (x, y), r
        else:
            # Fallback: create mask based on image center
            h, w = gray.shape
            center = (w//2, h//2)
            radius = min(w, h)//4
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, center, radius, 255, -1)
            
            return mask, center, radius

if __name__ == "__main__":
    # Create sample model for demonstration
    create_sample_model()
    
    # Test with sample image (you can replace with actual iris image)
    print("\nTo test iris segmentation:")
    print("1. Place iris images in a folder")
    print("2. Use IrisSegmentationModel class to segment iris regions")
    print("3. For production use, train the U-Net model on labeled iris segmentation dataset")