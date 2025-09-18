# === END CONFIGURATION ===
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import os
import open3d as o3d

class FlexibleGelDetector:
    def __init__(self):
        """
        Initialize gel detector with configurable parameters
        All tuning parameters are defined here for easy modification
        """
        # === CONFIGURATION PARAMETERS ===
        # Target position and tolerance
        self.EXPECTED_POSITION = (896, 980)        # (x, y) coordinates where gel is expected, None for basic detection
        self.TOLERANCE_PERCENT = 8.0        # Allowed deviation from expected position (5-10%)
        
        # Basic detection mode options
        self.BASIC_DETECTION_MODE = "top_left"  # Options: "strongest", "top_left", "top_right", "bottom_left", "bottom_right"
        
        # Circle detection parameters
        self.MIN_RADIUS = 45                 # Minimum circle radius to detect
        self.MAX_RADIUS = 58                 # Maximum circle radius to detect
        self.MIN_DIST = 30                   # Minimum distance between circle centers
        self.PARAM1 = 50                     # Upper threshold for edge detection
        self.PARAM2 = 30                     # Accumulator threshold for center detection
        
        # Image preprocessing parameters
        self.BLUR_KERNEL = (9, 9)            # Gaussian blur kernel size
        self.BLUR_SIGMA = 2                  # Gaussian blur sigma
        
        # Camera intrinsic matrix (from your manual selection code)
        self.intrinsic_matrix = np.array([
            [2322.6, 0, 1047.94],
            [0, 2322.08, 806.359],
            [0, 0, 1]
        ], dtype=np.float32)
        
    def rgb_to_depth_coordinates(self, pixel_coords: Tuple[int, int], depth_map: np.ndarray) -> Optional[np.ndarray]:
        """
        Convert 2D image pixel to 3D coordinates using depth map
        (Integrated from your manual selection code)
        
        Args:
            pixel_coords: (u, v) pixel coordinates in image
            depth_map: Depth map as numpy array
            
        Returns:
            3D coordinates as [x, y, z] array or None if invalid depth
        """
        u, v = pixel_coords
        
        # Check bounds
        if v >= depth_map.shape[0] or u >= depth_map.shape[1] or v < 0 or u < 0:
            return None
            
        z = depth_map[v, u]  # depth in mm (or meters if already converted)
        if z == 0:
            return None
            
        fx, fy = self.intrinsic_matrix[0, 0], self.intrinsic_matrix[1, 1]
        cx, cy = self.intrinsic_matrix[0, 2], self.intrinsic_matrix[1, 2]
        
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        return np.array([x, y, z])
    
    def visualize_point_on_pcd(self, pcd_path: str, point_3d: np.ndarray, window_name: str = "Detected Gel in 3D"):
        """
        Visualize the detected 3D point on the point cloud
        (Integrated from your manual selection code)
        
        Args:
            pcd_path: Path to point cloud file
            point_3d: 3D coordinates of detected gel
            window_name: Window title for visualization
        """
        try:
            pcd = o3d.io.read_point_cloud(pcd_path)
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=5)
            sphere.translate(point_3d)
            sphere.paint_uniform_color([1.0, 0, 0])  # Red sphere for detected gel
            o3d.visualization.draw_geometries([pcd, sphere], window_name=window_name)
        except Exception as e:
            print(f"Warning: Could not visualize point cloud: {e}")

    def select_circle_basic_mode(self, circles: np.ndarray) -> np.ndarray:
        """
        Select circle based on basic detection mode
        
        Args:
            circles: Array of detected circles (x, y, radius)
            
        Returns:
            Selected circle
        """
        if len(circles) == 0:
            return None
        
        if self.BASIC_DETECTION_MODE == "strongest":
            # Return first circle (strongest detection)
            return circles[0]
        
        elif self.BASIC_DETECTION_MODE == "top_left":
            # Return circle closest to top-left corner (0, 0)
            distances = [np.sqrt(c[0]**2 + c[1]**2) for c in circles]
            return circles[np.argmin(distances)]
        
        elif self.BASIC_DETECTION_MODE == "top_right":
            # Assuming image width for calculation (you can adjust this)
            image_width = 1000  # Adjust based on your typical image width
            distances = [np.sqrt((image_width - c[0])**2 + c[1]**2) for c in circles]
            return circles[np.argmin(distances)]
        
        elif self.BASIC_DETECTION_MODE == "bottom_left":
            # Assuming image height for calculation (you can adjust this)
            image_height = 800  # Adjust based on your typical image height
            distances = [np.sqrt(c[0]**2 + (image_height - c[1])**2) for c in circles]
            return circles[np.argmin(distances)]
        
        elif self.BASIC_DETECTION_MODE == "bottom_right":
            # Bottom-right corner
            image_width = 1000
            image_height = 800
            distances = [np.sqrt((image_width - c[0])**2 + (image_height - c[1])**2) for c in circles]
            return circles[np.argmin(distances)]
        
        else:
            # Default to strongest if invalid mode
            return circles[0]
        
    def detect_circular_objects(self, image: np.ndarray):
        """
        Detect circular objects (gels) using HoughCircles
        
        Args:
            image: Input grayscale image
            
        Returns:
            Array of detected circles (x, y, radius)
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, self.BLUR_KERNEL, self.BLUR_SIGMA)
        
        # Detect circles using HoughCircles
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=self.MIN_DIST,
            param1=self.PARAM1,
            param2=self.PARAM2,
            minRadius=self.MIN_RADIUS,
            maxRadius=self.MAX_RADIUS
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return circles
        return np.array([])
    
    def is_in_expected_region(self, detected_pos: Tuple[int, int]) -> bool:
        """
        Check if detected position is within tolerance of expected position
        
        Args:
            detected_pos: (x, y) coordinates of detected gel
            
        Returns:
            True if within tolerance, False otherwise (or True if no expected position)
        """
        if self.EXPECTED_POSITION is None:
            return True  # No expected position means always within region
        
        expected_x, expected_y = self.EXPECTED_POSITION
        detected_x, detected_y = detected_pos
        
        # Calculate tolerance in pixels
        tolerance_x = int(expected_x * self.TOLERANCE_PERCENT / 100)
        tolerance_y = int(expected_y * self.TOLERANCE_PERCENT / 100)
        
        # Check if within tolerance
        return (abs(detected_x - expected_x) <= tolerance_x and 
                abs(detected_y - expected_y) <= tolerance_y)
    
    def detect_gel_with_3d(self, image_path: str, depth_path: str, pcd_path: str = None) -> dict:
        """
        Main detection function with 3D coordinate calculation
        
        Args:
            image_path: Path to input image
            depth_path: Path to depth map (.npy file)
            pcd_path: Optional path to point cloud file for visualization
            
        Returns:
            Dictionary with detection results including 3D coordinates
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Could not load image'}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Load depth map
        try:
            depth_map = np.load(depth_path)
        except Exception as e:
            return {'error': f'Could not load depth map: {e}'}
        
        results = {
            'gel_detected': False,
            'position': None,
            'position_3d': None,
            'radius': None,
            'confidence': 0.0,
            'in_expected_region': False,
            'all_circles_found': 0,
            'distance_from_expected': None,
            'depth_value': None
        }
        
        # Detect circles
        circles = self.detect_circular_objects(gray)
        results['all_circles_found'] = len(circles)
        
        if len(circles) > 0:
            if self.EXPECTED_POSITION is not None:
                # TARGETED DETECTION: Find circle closest to expected position
                distances = [np.sqrt((c[0] - self.EXPECTED_POSITION[0])**2 + 
                                   (c[1] - self.EXPECTED_POSITION[1])**2) for c in circles]
                best_circle_idx = np.argmin(distances)
                best_circle = circles[best_circle_idx]
                closest_distance = distances[best_circle_idx]
                
                # Calculate confidence based on distance (closer = higher confidence)
                max_distance = max(distances) if max(distances) > 0 else 1
                confidence = 1.0 - (closest_distance / max_distance)
            else:
                # BASIC DETECTION: Select circle based on mode
                best_circle = self.select_circle_basic_mode(circles)
                if best_circle is None:
                    return results
                    
                closest_distance = None
                confidence = 0.8  # Default confidence for basic detection
            
            # Get 3D coordinates using depth map
            pixel_coords = (int(best_circle[0]), int(best_circle[1]))
            point_3d = self.rgb_to_depth_coordinates(pixel_coords, depth_map)
            
            results.update({
                'gel_detected': True,
                'position': pixel_coords,
                'position_3d': point_3d.tolist() if point_3d is not None else None,
                'radius': int(best_circle[2]),
                'confidence': round(confidence, 2),
                'in_expected_region': self.is_in_expected_region(pixel_coords),
                'distance_from_expected': round(closest_distance, 1) if closest_distance is not None else None,
                'depth_value': float(depth_map[pixel_coords[1], pixel_coords[0]]) if point_3d is not None else None
            })
            
            # Optional: Visualize on point cloud
            if pcd_path and point_3d is not None:
                self.visualize_point_on_pcd(pcd_path, point_3d)
        
        return results
    
    def detect_gel(self, image_path: str) -> dict:
        """
        Original detection function (unchanged for compatibility)
        
        Args:
            image_path: Path to input image
            
        Returns:
            Dictionary with detection results
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Could not load image'}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        results = {
            'gel_detected': False,
            'position': None,
            'radius': None,
            'confidence': 0.0,
            'in_expected_region': False,
            'all_circles_found': 0,
            'distance_from_expected': None
        }
        
        # Detect circles
        circles = self.detect_circular_objects(gray)
        results['all_circles_found'] = len(circles)
        
        if len(circles) > 0:
            if self.EXPECTED_POSITION is not None:
                # TARGETED DETECTION: Find circle closest to expected position
                distances = [np.sqrt((c[0] - self.EXPECTED_POSITION[0])**2 + 
                                   (c[1] - self.EXPECTED_POSITION[1])**2) for c in circles]
                best_circle_idx = np.argmin(distances)
                best_circle = circles[best_circle_idx]
                closest_distance = distances[best_circle_idx]
                
                # Calculate confidence based on distance (closer = higher confidence)
                max_distance = max(distances) if max(distances) > 0 else 1
                confidence = 1.0 - (closest_distance / max_distance)
            else:
                # BASIC DETECTION: Select circle based on mode
                best_circle = self.select_circle_basic_mode(circles)
                if best_circle is None:
                    return results
                    
                closest_distance = None
                confidence = 0.8  # Default confidence for basic detection
            
            results.update({
                'gel_detected': True,
                'position': (int(best_circle[0]), int(best_circle[1])),
                'radius': int(best_circle[2]),
                'confidence': round(confidence, 2),
                'in_expected_region': self.is_in_expected_region((best_circle[0], best_circle[1])),
                'distance_from_expected': round(closest_distance, 1) if closest_distance is not None else None
            })
        
        return results
    
    def detect_gel_from_image(self, image: np.ndarray) -> dict:
        """
        Detect gel from numpy image array instead of file path (unchanged for compatibility)
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary with detection results
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        results = {
            'gel_detected': False,
            'position': None,
            'radius': None,
            'confidence': 0.0,
            'in_expected_region': False,
            'all_circles_found': 0,
            'distance_from_expected': None
        }
        
        # Detect circles
        circles = self.detect_circular_objects(gray)
        results['all_circles_found'] = len(circles)
        
        if len(circles) > 0:
            if self.EXPECTED_POSITION is not None:
                # TARGETED DETECTION: Find circle closest to expected position
                distances = [np.sqrt((c[0] - self.EXPECTED_POSITION[0])**2 + 
                                   (c[1] - self.EXPECTED_POSITION[1])**2) for c in circles]
                best_circle_idx = np.argmin(distances)
                best_circle = circles[best_circle_idx]
                closest_distance = distances[best_circle_idx]
                
                # Calculate confidence based on distance
                max_distance = max(distances) if max(distances) > 0 else 1
                confidence = 1.0 - (closest_distance / max_distance)
            else:
                # BASIC DETECTION: Select circle based on mode
                best_circle = self.select_circle_basic_mode(circles)
                if best_circle is None:
                    return results
                    
                closest_distance = None
                confidence = 0.8  # Default confidence for basic detection
            
            results.update({
                'gel_detected': True,
                'position': (int(best_circle[0]), int(best_circle[1])),
                'radius': int(best_circle[2]),
                'confidence': round(confidence, 2),
                'in_expected_region': self.is_in_expected_region((best_circle[0], best_circle[1])),
                'distance_from_expected': round(closest_distance, 1) if closest_distance is not None else None
            })
        
        return results
    
    def visualize_detection(self, image_path: str, results: dict):
        """
        Visualize detection results (unchanged)
        
        Args:
            image_path: Path to input image
            results: Detection results from detect_gel()
        """
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(image_rgb)
        
        # Draw expected position and tolerance region (only if expected position is set)
        if self.EXPECTED_POSITION is not None:
            plt.scatter(self.EXPECTED_POSITION[0], self.EXPECTED_POSITION[1], 
                       c='blue', s=100, marker='x', linewidth=3, label='Expected Position')
            
            # Draw tolerance region
            tolerance_x = int(self.EXPECTED_POSITION[0] * self.TOLERANCE_PERCENT / 100)
            tolerance_y = int(self.EXPECTED_POSITION[1] * self.TOLERANCE_PERCENT / 100)
            
            circle = plt.Circle(self.EXPECTED_POSITION, max(tolerance_x, tolerance_y), 
                              fill=False, color='blue', linestyle='--', alpha=0.5, 
                              label=f'Tolerance Region ({self.TOLERANCE_PERCENT}%)')
            plt.gca().add_patch(circle)
        
        # Draw detected position
        if results['gel_detected']:
            if self.EXPECTED_POSITION is not None:
                # Targeted detection visualization
                color = 'green' if results['in_expected_region'] else 'red'
                status = 'PASS' if results['in_expected_region'] else 'FAIL'
                label = f'Detected Gel - {status} (conf: {results["confidence"]})'
                
                # Add distance text
                if results['distance_from_expected'] is not None:
                    plt.text(results['position'][0], results['position'][1] + results['radius'] + 15,
                            f'Distance: {results["distance_from_expected"]}px', 
                            ha='center', color=color, fontweight='bold')
            else:
                # Basic detection visualization
                color = 'green'
                label = f'Detected Gel (conf: {results["confidence"]})'
            
            plt.scatter(results['position'][0], results['position'][1], 
                       c=color, s=150, marker='o', alpha=0.7, label=label)
            
            # Draw detected circle
            circle = plt.Circle(results['position'], results['radius'], 
                              fill=False, color=color, linewidth=2)
            plt.gca().add_patch(circle)
            
            # Add 3D coordinates if available
            if 'position_3d' in results and results['position_3d'] is not None:
                plt.text(results['position'][0], results['position'][1] - results['radius'] - 15,
                        f'3D: ({results["position_3d"][0]:.1f}, {results["position_3d"][1]:.1f}, {results["position_3d"][2]:.1f})', 
                        ha='center', color=color, fontweight='bold')
        
        detection_mode = "Targeted" if self.EXPECTED_POSITION is not None else "Basic"
        plt.title(f'{detection_mode} Gel Detection - Found {results["all_circles_found"]} circles total')
        plt.legend()
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def print_detection_summary(self, results: dict):
        """
        Print a formatted summary of detection results (enhanced with 3D info)
        
        Args:
            results: Detection results from detect_gel() or detect_gel_with_3d()
        """
        detection_mode = "TARGETED" if self.EXPECTED_POSITION is not None else "BASIC"
        print(f"=== {detection_mode} GEL DETECTION RESULTS ===")
        
        if self.EXPECTED_POSITION is not None:
            print(f"Expected Position: {self.EXPECTED_POSITION}")
            print(f"Tolerance: {self.TOLERANCE_PERCENT}%")
        else:
            print("Mode: Basic detection (no target position)")
        
        print("-" * 40)
        
        if 'error' in results:
            print(f"ERROR: {results['error']}")
            return
        
        print(f"Gel Detected: {'YES' if results['gel_detected'] else 'NO'}")
        print(f"Total Circles Found: {results['all_circles_found']}")
        
        if results['gel_detected']:
            if self.EXPECTED_POSITION is not None:
                # Targeted detection results
                status = 'PASS ✓' if results['in_expected_region'] else 'FAIL ✗'
                print(f"Detection Status: {status}")
                print(f"Distance from Expected: {results['distance_from_expected']} pixels")
            else:
                # Basic detection results
                print("Detection Status: SUCCESS ✓")
                
            print(f"Detected Position (2D): {results['position']}")
            print(f"Radius: {results['radius']} pixels")
            print(f"Confidence: {results['confidence']}")
            
            # Print 3D information if available
            if 'position_3d' in results:
                if results['position_3d'] is not None:
                    print("3D Coordinates: [{}]".format(', '.join(f"{coord:.8f}" for coord in results['position_3d'])))
                    print(f"Depth Value: {results['depth_value']} mm")
                else:
                    print("3D Coordinates: Not available (invalid depth)")
        
        print("=" * 40)

# Example usage function for 3D detection
def detect_gel_3d_example():
    """
    Example function showing how to use the new 3D detection capability
    """
    # Initialize detector
    detector = FlexibleGelDetector()
    
    # File paths (adjust these to your actual file paths)
    image_path = "texture_gamma_corrected.png"
    depth_path = "depth_map_mm.npy" 
    pcd_path = "colored_point_cloud.pcd"  # Optional
    
    # Perform detection with 3D coordinates
    results = detector.detect_gel_with_3d(image_path, depth_path, pcd_path)
    
    # Print results
    detector.print_detection_summary(results)
    
    # Visualize (includes 3D coordinates in the plot)
    if not 'error' in results:
        detector.visualize_detection(image_path, results)
    
    return results

# Main execution function (unchanged for compatibility)
def main():
    """
    Main function to run gel detection
    Modify the CONFIGURATION PARAMETERS in __init__ to tune detection
    
    Set EXPECTED_POSITION to None for basic detection
    Set EXPECTED_POSITION to (x, y) for targeted detection
    """
    # Initialize detector (all parameters are set in __init__)
    detector = FlexibleGelDetector()
    
    # Print current configuration
    print("CURRENT CONFIGURATION:")
    if detector.EXPECTED_POSITION is not None:
        print(f"Mode: TARGETED DETECTION")
        print(f"Expected Position: {detector.EXPECTED_POSITION}")
        print(f"Tolerance: {detector.TOLERANCE_PERCENT}%")
    else:
        print(f"Mode: BASIC DETECTION")
        print("Will detect the first/best circle found")
    
    print(f"Radius Range: {detector.MIN_RADIUS}-{detector.MAX_RADIUS} pixels")
    print(f"Detection Parameters: param1={detector.PARAM1}, param2={detector.PARAM2}")
    print()
    
    # Process all images in the grl folder
    grl_folder = "grl"
    image_extensions = [".png", ".jpg", ".jpeg"]
    
    # Get all image files in the grl folder
    image_files = []
    for filename in os.listdir(grl_folder):
        file_ext = os.path.splitext(filename)[1].lower()
        if file_ext in image_extensions:
            image_files.append(os.path.join(grl_folder, filename))
    
    print(f"Found {len(image_files)} images in the {grl_folder} folder.")
    print("-" * 50)
    
    # Process each image
    for image_path in image_files:
        print(f"\nProcessing image: {image_path}")
        
        # Perform detection
        results = detector.detect_gel(image_path)
        
        # Print results summary
        detector.print_detection_summary(results)
        
        # Visualize results
        detector.visualize_detection(image_path, results)
        
        # Optional: Wait for user input before processing next image
        input("Press Enter to continue to the next image...")
    
    print("\nAll images processed.")
    return results

if __name__ == "__main__":
    detect_gel_3d_example()