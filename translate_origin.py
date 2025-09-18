import numpy as np
from typing import Dict, List

def update_gel_coordinates(gel_id: int, new_coordinates: List[float], 
                          gel_data: Dict[int, List[float]]) -> Dict[int, List[float]]:
    """
    Update gel coordinates by replacing one gel's position and adjusting all others
    based on their relative distances to maintain spatial relationships.
    
    Args:
        gel_id (int): ID of the gel to replace coordinates for
        new_coordinates (List[float]): New [x, y, z] coordinates for the specified gel
        gel_data (Dict[int, List[float]]): Dictionary mapping gel IDs to their coordinates
    
    Returns:
        Dict[int, List[float]]: Updated gel coordinates dictionary
    """
    if gel_id not in gel_data:
        raise ValueError(f"Gel ID {gel_id} not found in gel data")
    
    # Convert to numpy arrays for easier calculation
    gel_positions = {k: np.array(v) for k, v in gel_data.items()}
    old_position = gel_positions[gel_id].copy()
    new_position = np.array(new_coordinates)
    
    # Calculate the translation vector
    translation_vector = new_position - old_position
    
    # Calculate distances from the old position to all other gels
    distances = {}
    for other_id, other_pos in gel_positions.items():
        if other_id != gel_id:
            distances[other_id] = np.linalg.norm(other_pos - old_position)
    
    # Update all gel positions
    updated_positions = {}
    
    # Set the new position for the target gel
    updated_positions[gel_id] = new_coordinates
    
    # Update positions of all other gels to maintain relative spatial relationships
    for other_id, other_pos in gel_positions.items():
        if other_id != gel_id:
            # Calculate the unit vector from old position to this gel
            direction_vector = other_pos - old_position
            distance = distances[other_id]
            
            if distance > 0:  # Avoid division by zero
                unit_vector = direction_vector / distance
                # Place the gel at the same distance from the new position
                new_other_pos = new_position + unit_vector * distance
                updated_positions[other_id] = new_other_pos.tolist()
            else:
                # If distance is 0 (same position), just apply translation
                updated_positions[other_id] = (other_pos + translation_vector).tolist()
    
    return updated_positions

# Initial gel data from your table
gel_data = {
    1: [78.08827702, -31.80127124, 414.02505493],
    2: [56.45650677, -31.18940231, 420.19439697],
    3: [34.47351707, -30.86900521, 425.75863647],
    4: [113.88890868, -7.97655625, 399.5383606],
    5: [101.65265456, -8.73677238, 402.8571167],
    6: [70.86716754, -13.89086927, 401.39508057],
    7: [71.20145137, -8.3580115, 401.33105469],
    8: [44.9856918, -13.41807122, 408.04400635],
    9: [44.33112047, -7.45156873, 408.48782349],
    10: [23.53569087, -11.47260549, 413.93286133],
    11: [23.17909274, -6.48129472, 413.93002319],
    12: [64.35520474, 12.87899155, 406.10601807],
    13: [64.36132239, 26.87265741, 406.1446228],
    14: [39.63797245, 17.98511112, 410.88607788],
    15: [15.81368315, 17.89737547, 417.08877563],
    16: [28.37499892, 46.62128299, 416.95401001],
    17: [72.52210715, 51.05295948, 400.9899292],
    18: [63.24306353, 51.71658676, 403.47283936],
    19: [75.70126721, 59.59647123, 405.06784058],
    20: [64.32712767, 60.04945021, 408.14666748],
    21: [77.30421162, 80.71574707, 402.51702881],
    22: [34.5937588, 78.38934229, 414.0340271],
    23: [42.57648919, 85.79664183, 411.9309082],
    24: [99.2333119, 89.66764287, 394.61575317],
    25: [98.61419456, 94.48393988, 394.85797119],
    26: [113.79749881, 113.40709128, 399.21768188],
    27: [103.21611562, 114.59802709, 402.19061279],
    28: [66.01055683, 112.75633259, 405.53378296],
    29: [41.70045449, 104.53790232, 410.29168701],
    30: [17.94780503, 105.78778046, 416.60552979]
}

# Example usage
if __name__ == "__main__":
    # Example: Replace gel 1's coordinates with new ones
    new_coords = [-28.67485046, 32.77771759, 438.33245850]
    updated_gel_data = update_gel_coordinates(3, new_coords, gel_data)
    
    print("Updated gel coordinates:")
    for gel_id, coords in sorted(updated_gel_data.items()):
        print(f"Gel {gel_id}: [{coords[0]:.8f}, {coords[1]:.8f}, {coords[2]:.8f}]")
    
    # Verify that distances are preserved
    print("\nDistance verification (distances from selected gel to others should be preserved):")
    old_pos_1 = np.array(gel_data[3])
    new_pos_1 = np.array(updated_gel_data[3])
    
    for other_id in range(1,31):  # Check a few gels
        old_other = np.array(gel_data[other_id])
        new_other = np.array(updated_gel_data[other_id])
        
        old_distance = np.linalg.norm(old_other - old_pos_1)
        new_distance = np.linalg.norm(new_other - new_pos_1)
        
        print(f"Gel 3 to Gel {other_id}: Old distance = {old_distance:.6f}, New distance = {new_distance:.6f}")