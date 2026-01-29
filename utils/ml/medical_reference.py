"""Medical reference ranges and dataclasses for laboratory test values."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class Sex(Enum):
    """Biological sex categories for sex-specific medical reference ranges."""

    MALE = "M"
    FEMALE = "F"


@dataclass(frozen=True)
class Range:
    """Immutable container for lower and upper bounds of a reference range."""

    lower: Optional[float]
    upper: Optional[float]


@dataclass
class ReferenceRange:
    """Medical reference range for laboratory tests with optional sex-specific bounds."""

    feature_name: str
    unit: str
    ranges: Dict[Optional[Sex], Range] = field(default_factory=dict)
    source: Optional[str] = None

    def get_range(self, sex: Optional[Sex] = None) -> Range:
        """Get appropriate reference range based on sex if available."""
        return self.ranges.get(sex) or self.ranges.get(None) or Range(None, None)

    def is_below_range(self, value: float, sex: Optional[Sex] = None) -> bool:
        """Check if value is below the normal lower bound."""
        r = self.get_range(sex)
        return r.lower is not None and value < r.lower

    def is_above_range(self, value: float, sex: Optional[Sex] = None) -> bool:
        """Check if value is above the normal upper bound."""
        r = self.get_range(sex)
        return r.upper is not None and value > r.upper


# Medical reference ranges adapted to dataset units
REFERENCE_RANGES: Dict[str, ReferenceRange] = {
    "hba1c": ReferenceRange(
        feature_name="hba1c",
        unit="%",
        ranges={None: Range(4.0, 5.6)},
        source="ADA 2024",
    ),
    "fasting_blood_glucose": ReferenceRange(
        feature_name="fasting_blood_glucose",
        unit="g/L",
        ranges={None: Range(0.70, 1.00)},
        source="ADA 2024",
    ),
    "cholesterol": ReferenceRange(
        feature_name="cholesterol",
        unit="g/L",
        ranges={None: Range(None, 2.00)},
        source="NCEP ATP III",
    ),
    "triglycerids": ReferenceRange(
        feature_name="triglycerids",
        unit="g/L",
        ranges={None: Range(None, 1.50)},
        source="NCEP ATP III",
    ),
    "glomerular_filtration_rate": ReferenceRange(
        feature_name="glomerular_filtration_rate",
        unit="mL/min",
        ranges={None: Range(90, None)},
        source="KDIGO Guidelines",
    ),
    "creatinine": ReferenceRange(
        feature_name="creatinine",
        unit="mg/L",
        ranges={None: Range(7, 13)},
        source="Clinical Lab Standards",
    ),
    "alanine_aminotransferase": ReferenceRange(
        feature_name="alanine_aminotransferase",
        unit="U/L",
        ranges={None: Range(7, 56)},
        source="Clinical Lab Standards",
    ),
    "aspartate_aminotransferase": ReferenceRange(
        feature_name="aspartate_aminotransferase",
        unit="U/L",
        ranges={None: Range(10, 40)},
        source="Clinical Lab Standards",
    ),
    "CRP": ReferenceRange(
        feature_name="CRP",
        unit="mg/L",
        ranges={None: Range(None, 3.0)},
        source="Clinical Lab Standards",
    ),
    "erythrocytes": ReferenceRange(
        feature_name="erythrocytes",
        unit="10*12/L",
        # ranges={
        #     Sex.MALE: Range(45, 55),  # 4.5-5.5 × 10^12/L (CORRECTED from 4.0-5.5)
        #     Sex.FEMALE: Range(40, 50),  # 4.0-5.0 × 10^12/L (sex-specific)
        # },
        ranges={
            None: Range(40, 55),
        },
        source="WHO Guidelines",
    ),
    "leukocytes": ReferenceRange(
        feature_name="leukocytes",
        unit="10*9/L",
        ranges={None: Range(4.0, 11.0)},
        source="Clinical Lab Standards",
    ),
    "hemoglobin": ReferenceRange(
        feature_name="hemoglobin",
        unit="g/L",
        # ranges={
        #     Sex.MALE: Range(140, 170),  # 140-170 g/L (converted from 14-17 g/dL)
        #     Sex.FEMALE: Range(120, 160),  # 120-160 g/L (converted from 12-16 g/dL)
        # },
        ranges={
            None: Range(120, 170),
        },
        source="WHO Guidelines",
    ),
}

# Diabetes diagnostic thresholds (ADA Standards of Care 2024)
HBA1C_DIABETES_RANGE = ReferenceRange(
    feature_name="hba1c",
    unit="%",
    ranges={None: Range(None, 6.5)},
    source="ADA Standards of Care 2024",
)

FASTING_GLUCOSE_DIABETES_RANGE = ReferenceRange(
    feature_name="fasting_blood_glucose",
    unit="g/L",
    ranges={None: Range(None, 1.26)},
    source="ADA Standards of Care 2024",
)
