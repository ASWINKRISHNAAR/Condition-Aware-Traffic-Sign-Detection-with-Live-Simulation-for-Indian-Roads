"""
Taxonomy and class definitions for Indian Traffic Sign Detection.
Defines the 8 safety-critical priority classes and 22 hard-negative / additional classes.
"""
from typing import Dict, Any, List
from pydantic import BaseModel

class SignClass(BaseModel):
    id: int
    name: str
    code: str
    shape: str  # octagonal, circular, triangular, rectangular
    category: str  # regulatory, cautionary, informatory
    color: str  # red, blue, yellow, green
    is_priority: bool
    importance_reason: str
    confusable_with: List[int] = []  # IDs of confusable classes for crop re-classifier

CLASSES: List[SignClass] = [
    # 8 Priority Safety-Critical Classes
    SignClass(
        id=0,
        name="Stop",
        code="PRIO_STOP",
        shape="octagonal",
        category="regulatory",
        color="#DC2626",
        is_priority=True,
        importance_reason="Missing it risks immediate high-speed collision at blind junctions.",
        confusable_with=[2, 24]
    ),
    SignClass(
        id=1,
        name="Give Way",
        code="PRIO_GIVE_WAY",
        shape="inverted_triangular",
        category="regulatory",
        color="#EF4444",
        is_priority=True,
        importance_reason="Controls right-of-way at uncontrolled intersections and merges.",
        confusable_with=[4, 5, 6, 7]
    ),
    SignClass(
        id=2,
        name="No Entry",
        code="PRIO_NO_ENTRY",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=True,
        importance_reason="Prevents catastrophic head-on collisions from wrong-way driving on one-ways/flyovers.",
        confusable_with=[0, 3, 28]
    ),
    SignClass(
        id=3,
        name="Speed Limit 50",
        code="PRIO_SL_50",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=True,
        importance_reason="Safety compliance in urban corridors; digit 5 easily confused with 6, 8, or 3.",
        confusable_with=[8, 9, 10, 11, 12, 13, 14]
    ),
    SignClass(
        id=4,
        name="Pedestrian Crossing",
        code="PRIO_PEDESTRIAN",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=True,
        importance_reason="Protects vulnerable road users in high-density pedestrian corridors.",
        confusable_with=[5, 21, 23]
    ),
    SignClass(
        id=5,
        name="School Ahead",
        code="PRIO_SCHOOL",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=True,
        importance_reason="Vulnerable children zone requiring mandatory speed reduction to <25 km/h.",
        confusable_with=[4, 21]
    ),
    SignClass(
        id=6,
        name="Speed Breaker",
        code="PRIO_SPEED_BREAKER",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=True,
        importance_reason="High risk on Indian roads: often unpainted or damaged, severe chassis/rollover hazard.",
        confusable_with=[17, 18, 19]
    ),
    SignClass(
        id=7,
        name="Hairpin Bend",
        code="PRIO_HAIRPIN_BEND",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=True,
        importance_reason="Crucial on Indian ghat/hill roads; often visible only as tiny distant targets (<32px).",
        confusable_with=[15, 16]
    ),

    # 22 Additional & Hard-Negative Classes
    SignClass(
        id=8,
        name="Speed Limit 20",
        code="ADD_SL_20",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="School/hospital zone limit; hard negative for digit re-classification.",
        confusable_with=[3, 9, 10]
    ),
    SignClass(
        id=9,
        name="Speed Limit 30",
        code="ADD_SL_30",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Residential limit; hard negative for 50/80.",
        confusable_with=[3, 8, 11]
    ),
    SignClass(
        id=10,
        name="Speed Limit 40",
        code="ADD_SL_40",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Arterial limit; hard negative for 50.",
        confusable_with=[3, 8]
    ),
    SignClass(
        id=11,
        name="Speed Limit 60",
        code="ADD_SL_60",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="City ring road limit; prime hard negative for Speed Limit 50.",
        confusable_with=[3, 13]
    ),
    SignClass(
        id=12,
        name="Speed Limit 70",
        code="ADD_SL_70",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Semi-expressway limit.",
        confusable_with=[3]
    ),
    SignClass(
        id=13,
        name="Speed Limit 80",
        code="ADD_SL_80",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="National highway limit; curve of 8 easily confused with 5 or 6 in low visibility.",
        confusable_with=[3, 11]
    ),
    SignClass(
        id=14,
        name="Speed Limit 100",
        code="ADD_SL_100",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Expressway speed limit.",
        confusable_with=[3]
    ),
    SignClass(
        id=15,
        name="Right Curve",
        code="ADD_CURVE_RIGHT",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Curve warning; directional hard negative for Hairpin Bend.",
        confusable_with=[7, 16]
    ),
    SignClass(
        id=16,
        name="Left Curve",
        code="ADD_CURVE_LEFT",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Curve warning; directional sign demonstrating why horizontal flip must be disabled.",
        confusable_with=[7, 15]
    ),
    SignClass(
        id=17,
        name="Steep Ascent",
        code="ADD_STEEP_ASCENT",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Incline warning on mountain roads.",
        confusable_with=[6, 18]
    ),
    SignClass(
        id=18,
        name="Steep Descent",
        code="ADD_STEEP_DESCENT",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Decline warning; gear selection advisory.",
        confusable_with=[6, 17]
    ),
    SignClass(
        id=19,
        name="Narrow Road Ahead",
        code="ADD_NARROW_ROAD",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Bridge/culvert bottlenecks common on state highways.",
        confusable_with=[6]
    ),
    SignClass(
        id=20,
        name="Road Work",
        code="ADD_ROAD_WORK",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Construction and diversion hazard.",
        confusable_with=[4, 5, 23]
    ),
    SignClass(
        id=21,
        name="Cattle Crossing",
        code="ADD_CATTLE",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Unpredictable livestock intrusion on rural highways.",
        confusable_with=[4, 22]
    ),
    SignClass(
        id=22,
        name="Cycle Crossing",
        code="ADD_CYCLE",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Slow-moving non-motorized traffic zone.",
        confusable_with=[4, 21]
    ),
    SignClass(
        id=23,
        name="Men at Work",
        code="ADD_MEN_WORK",
        shape="triangular",
        category="cautionary",
        color="#F59E0B",
        is_priority=False,
        importance_reason="Manual labor hazard on carriageway.",
        confusable_with=[4, 5, 20]
    ),
    SignClass(
        id=24,
        name="Horn Prohibited",
        code="ADD_NO_HORN",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Silent zone around hospitals/courts.",
        confusable_with=[2, 28]
    ),
    SignClass(
        id=25,
        name="Compulsory Ahead",
        code="ADD_COMP_AHEAD",
        shape="circular",
        category="mandatory",
        color="#2563EB",
        is_priority=False,
        importance_reason="Mandatory direction of flow.",
        confusable_with=[26, 27]
    ),
    SignClass(
        id=26,
        name="Compulsory Turn Left",
        code="ADD_COMP_LEFT",
        shape="circular",
        category="mandatory",
        color="#2563EB",
        is_priority=False,
        importance_reason="Mandatory lane turning left.",
        confusable_with=[25, 27]
    ),
    SignClass(
        id=27,
        name="Compulsory Turn Right",
        code="ADD_COMP_RIGHT",
        shape="circular",
        category="mandatory",
        color="#2563EB",
        is_priority=False,
        importance_reason="Mandatory lane turning right.",
        confusable_with=[25, 26]
    ),
    SignClass(
        id=28,
        name="No Overtaking",
        code="ADD_NO_OVERTAKE",
        shape="circular",
        category="regulatory",
        color="#DC2626",
        is_priority=False,
        importance_reason="Strict ban on passing on blind curves.",
        confusable_with=[2, 3]
    ),
    SignClass(
        id=29,
        name="Roundabout",
        code="ADD_ROUNDABOUT",
        shape="circular",
        category="mandatory",
        color="#2563EB",
        is_priority=False,
        importance_reason="Circular junction priority control.",
        confusable_with=[25]
    ),
]

CLASS_MAP: Dict[int, SignClass] = {c.id: c for c in CLASSES}
CLASS_NAMES: List[str] = [c.name for c in CLASSES]
PRIORITY_CLASSES: List[SignClass] = [c for c in CLASSES if c.is_priority]
PRIORITY_IDS: List[int] = [c.id for c in PRIORITY_CLASSES]

# Scene condition taxonomies
ROAD_TYPES = [
    {"id": "highway", "name": "Highway", "desc": "Divided multi-lane asphalt, high speed, wide verge"},
    {"id": "city", "name": "City Arterial", "desc": "Urban corridor with buildings, overhead wires, dense signs"},
    {"id": "rural", "name": "Rural Road", "desc": "Undivided single carriageway, vegetation, tree shade"},
    {"id": "mountain_ghat", "name": "Mountain / Ghat Road", "desc": "Winding gradient, steep cut slope, hairpins, distant signs"}
]

LIGHTING_CONDITIONS = [
    {"id": "daylight", "name": "Daylight", "desc": "Balanced natural illumination, high contrast", "risk_factor": 1.0},
    {"id": "cloudy", "name": "Overcast / Cloudy", "desc": "Diffuse shadows, lowered saturation", "risk_factor": 1.1},
    {"id": "evening", "name": "Evening / Sunset", "desc": "Warm golden raking light, long contrasty shadows", "risk_factor": 1.25},
    {"id": "night", "name": "Night", "desc": "Low ambient, localized headlight beam coverage", "risk_factor": 1.8},
    {"id": "headlight_glare", "name": "Headlight Glare", "desc": "Direct opposing high-beam flare, blooming, sensor clipping", "risk_factor": 2.2},
    {"id": "backlighting", "name": "Backlighting", "desc": "Sun directly behind sign, silhouetting, loss of symbol detail", "risk_factor": 1.7}
]

WEATHER_CONDITIONS = [
    {"id": "clear", "name": "Clear", "desc": "Dry atmosphere, standard optical visibility", "attenuation": 1.0},
    {"id": "rain", "name": "Rain", "desc": "Raindrop streaks, optical distortion, reduced clarity", "attenuation": 1.4},
    {"id": "fog", "name": "Fog / Haze", "desc": "Aerosol scattering, severe loss of contrast on distant targets", "attenuation": 2.1},
    {"id": "wet_road", "name": "Wet Road", "desc": "Specular ground reflections, mirror glare, altered scene luminance", "attenuation": 1.3}
]

SIGN_CONDITIONS = [
    {"id": "normal", "name": "Pristine / Normal"},
    {"id": "occluded", "name": "Partially Occluded (Tree/Pole)"},
    {"id": "faded", "name": "Sun-Faded Pigment"},
    {"id": "dirty_damaged", "name": "Dust / Mud Splatter / Dent"},
    {"id": "small_distant", "name": "Small / Far Distance (<32px)"}
]
