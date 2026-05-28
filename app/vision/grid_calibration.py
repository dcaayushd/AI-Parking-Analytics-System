"""
Grid-Based Parking Space Calibration System
Automatically handles structured parking lots (rows, columns, sides)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.models import Point, Polygon, ParkingSlot

logger = logging.getLogger(__name__)


@dataclass
class GridConfiguration:
    """Configuration for grid-based parking lot"""
    columns: int  # e.g., 8 columns (left-right)
    rows: int  # e.g., 15 rows (top-bottom)
    sides: int  # 1 or 2 (single-sided or double-sided)
    
    # Physical dimensions
    image_width: int
    image_height: int
    
    # Margins (pixels)
    margin_top: int = 50
    margin_bottom: int = 50
    margin_left: int = 50
    margin_right: int = 50
    
    # Spacing between spaces
    gutter_horizontal: int = 5  # Between columns
    gutter_vertical: int = 5  # Between rows
    
    def __post_init__(self):
        if self.sides not in [1, 2]:
            raise ValueError("Sides must be 1 or 2")
        if self.columns <= 0 or self.rows <= 0:
            raise ValueError("Columns and rows must be positive")


class GridSpaceCalibration:
    """
    Calibrates parking spaces based on grid layout
    Handles both single-sided (1 column of spaces) and double-sided (2 columns) layouts
    """
    
    def __init__(self, config: GridConfiguration):
        self.config = config
        self.spaces: dict[str, ParkingSlot] = {}
    
    def generate_grid_spaces(self, site_id: str, zone_id: str) -> dict[str, ParkingSlot]:
        """
        Generate parking space definitions based on grid configuration
        
        For an 8-column, 2-sided layout:
        - Left side: 8 columns × N rows (A1-A8, B1-B8, etc.)
        - Right side: 8 columns × N rows (Perm prefix or separate naming)
        """
        
        spaces = {}
        
        # Calculate available space for parking
        available_width = (
            self.config.image_width - 
            self.config.margin_left - 
            self.config.margin_right
        )
        available_height = (
            self.config.image_height - 
            self.config.margin_top - 
            self.config.margin_bottom
        )
        
        # Split width by columns and sides
        if self.config.sides == 2:
            # Two-sided: split width in half
            single_side_width = available_width / 2
            # Create left side first, then right side
            space_width = (single_side_width - 
                          ((self.config.columns - 1) * self.config.gutter_horizontal)) / self.config.columns
        else:
            space_width = (available_width - 
                         ((self.config.columns - 1) * self.config.gutter_horizontal)) / self.config.columns
        
        # Calculate space height
        space_height = (available_height - 
                       ((self.config.rows - 1) * self.config.gutter_vertical)) / self.config.rows
        
        logger.info(f"Grid calculation: space_width={space_width:.1f}, space_height={space_height:.1f}")
        
        # Generate left side spaces
        for row in range(self.config.rows):
            for col in range(self.config.columns):
                # Space ID: A1, A2, ... A8, B1, B2, etc.
                row_letter = chr(65 + row)  # A, B, C, ...
                space_id = f"{row_letter}{col + 1}"
                
                # Calculate position
                x1 = self.config.margin_left + col * (space_width + self.config.gutter_horizontal)
                y1 = self.config.margin_top + row * (space_height + self.config.gutter_vertical)
                x2 = x1 + space_width
                y2 = y1 + space_height
                
                polygon = self._create_rectangle_polygon(x1, y1, x2, y2)
                
                space = ParkingSlot(
                    id=space_id,
                    site_id=site_id,
                    zone_id=zone_id,
                    polygon=polygon,
                    slot_type="standard",
                    layout_version="grid-v1",
                    active=True
                )
                
                spaces[space_id] = space
        
        # Generate right side spaces if double-sided
        if self.config.sides == 2:
            offset_x = available_width / 2
            
            for row in range(self.config.rows):
                for col in range(self.config.columns):
                    # Space ID with P prefix for "Parking" side 2: P1, P2, ... P8, etc.
                    row_letter = chr(65 + row)
                    space_id = f"P{row_letter}{col + 1}"
                    
                    # Calculate position (offset by half width)
                    x1 = self.config.margin_left + offset_x + col * (space_width + self.config.gutter_horizontal)
                    y1 = self.config.margin_top + row * (space_height + self.config.gutter_vertical)
                    x2 = x1 + space_width
                    y2 = y1 + space_height
                    
                    polygon = self._create_rectangle_polygon(x1, y1, x2, y2)
                    
                    space = ParkingSlot(
                        id=space_id,
                        site_id=site_id,
                        zone_id=zone_id,
                        polygon=polygon,
                        slot_type="standard",
                        layout_version="grid-v1",
                        active=True
                    )
                    
                    spaces[space_id] = space
        
        self.spaces = spaces
        logger.info(f"Generated {len(spaces)} parking spaces from grid configuration")
        
        return spaces
    
    def _create_rectangle_polygon(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float
    ) -> Polygon:
        """Create a rectangular polygon from coordinates"""
        return Polygon(
            points=[
                Point(x=x1, y=y1),  # Top-left
                Point(x=x2, y=y1),  # Top-right
                Point(x=x2, y=y2),  # Bottom-right
                Point(x=x1, y=y2),  # Bottom-left
            ]
        )
    
    def get_spaces(self) -> dict[str, ParkingSlot]:
        """Get all generated spaces"""
        return self.spaces


class GridLayoutAnalyzer:
    """Analyzes and optimizes grid layout from actual parking lot image"""
    
    @staticmethod
    def detect_grid_structure(
        image_width: int,
        image_height: int,
        detected_spaces: int = 120
    ) -> GridConfiguration:
        """
        Infer grid structure from detected parking spaces
        
        Common patterns:
        - 8 columns × 15 rows × 1 side = 120 spaces
        - 8 columns × 7 rows × 2 sides = 112 spaces
        """
        
        # Common grid patterns
        patterns = [
            GridConfiguration(
                columns=8, rows=15, sides=1,
                image_width=image_width, image_height=image_height
            ),
            GridConfiguration(
                columns=8, rows=8, sides=2,
                image_width=image_width, image_height=image_height
            ),
            GridConfiguration(
                columns=10, rows=12, sides=1,
                image_width=image_width, image_height=image_height
            ),
        ]
        
        # Find best match
        best_config = patterns[0]
        best_diff = abs(
            (best_config.columns * best_config.rows * best_config.sides) - detected_spaces
        )
        
        for config in patterns[1:]:
            total_spaces = config.columns * config.rows * config.sides
            diff = abs(total_spaces - detected_spaces)
            if diff < best_diff:
                best_config = config
                best_diff = diff
        
        return best_config
    
    @staticmethod
    def validate_grid_alignment(spaces: list[ParkingSlot]) -> dict:
        """Validate that spaces are properly aligned in grid"""
        
        if not spaces:
            return {'valid': False, 'issues': ['No spaces to validate']}
        
        issues = []
        
        # Extract x and y coordinates
        x_coords = []
        y_coords = []
        
        for space in spaces:
            points = space.polygon.points
            x_coords.append(sum(p.x for p in points) / len(points))
            y_coords.append(sum(p.y for p in points) / len(points))
        
        # Check x alignment (columns)
        x_coords_sorted = sorted(set(x_coords))
        if len(x_coords_sorted) < 4:
            issues.append(f"Too few distinct x-coordinates: {len(x_coords_sorted)}")
        
        # Check y alignment (rows)
        y_coords_sorted = sorted(set(y_coords))
        if len(y_coords_sorted) < 4:
            issues.append(f"Too few distinct y-coordinates: {len(y_coords_sorted)}")
        
        # Check spacing consistency
        x_gaps = [x_coords_sorted[i+1] - x_coords_sorted[i] for i in range(len(x_coords_sorted)-1)]
        y_gaps = [y_coords_sorted[i+1] - y_coords_sorted[i] for i in range(len(y_coords_sorted)-1)]
        
        if x_gaps:
            x_gap_variance = max(x_gaps) - min(x_gaps)
            if x_gap_variance > max(x_gaps) * 0.2:  # More than 20% variance
                issues.append(f"Inconsistent x-spacing (variance: {x_gap_variance:.1f})")
        
        if y_gaps:
            y_gap_variance = max(y_gaps) - min(y_gaps)
            if y_gap_variance > max(y_gaps) * 0.2:
                issues.append(f"Inconsistent y-spacing (variance: {y_gap_variance:.1f})")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'columns': len(x_coords_sorted),
            'rows': len(y_coords_sorted),
            'total_spaces': len(spaces)
        }


class GridCalibrationService:
    """High-level service for grid calibration"""
    
    def __init__(self):
        self.current_config: Optional[GridConfiguration] = None
        self.current_calibration: Optional[GridSpaceCalibration] = None
    
    def setup_grid(
        self,
        image_width: int,
        image_height: int,
        columns: int = 8,
        rows: int = 15,
        sides: int = 1,
        margin_top: int = 30,
        margin_bottom: int = 30,
        margin_left: int = 30,
        margin_right: int = 30,
        gutter_horizontal: int = 5,
        gutter_vertical: int = 5,
    ) -> GridConfiguration:
        """Setup grid configuration"""
        
        config = GridConfiguration(
            columns=columns,
            rows=rows,
            sides=sides,
            image_width=image_width,
            image_height=image_height,
            margin_top=margin_top,
            margin_bottom=margin_bottom,
            margin_left=margin_left,
            margin_right=margin_right,
            gutter_horizontal=gutter_horizontal,
            gutter_vertical=gutter_vertical,
        )
        
        self.current_config = config
        self.current_calibration = GridSpaceCalibration(config)
        
        logger.info(f"Grid configured: {columns}×{rows}×{sides}={columns*rows*sides} spaces")
        
        return config
    
    def generate_spaces(
        self,
        site_id: str,
        zone_id: str
    ) -> dict[str, ParkingSlot]:
        """Generate spaces for current configuration"""
        
        if not self.current_calibration:
            raise ValueError("Grid not configured. Call setup_grid() first.")
        
        return self.current_calibration.generate_grid_spaces(site_id, zone_id)
    
    def get_current_config(self) -> Optional[GridConfiguration]:
        """Get current grid configuration"""
        return self.current_config


# Singleton instance
grid_calibration_service = GridCalibrationService()
