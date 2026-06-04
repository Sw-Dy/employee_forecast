from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(slots=True)
class AppConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    raw_data_path: Path = field(init=False)
    sqlite_path: Path = field(init=False)
    output_dir: Path = field(init=False)

    default_shift_start: str = field(default_factory=lambda: os.getenv("DEFAULT_SHIFT_START", "09:30"))
    default_shift_end: str = field(default_factory=lambda: os.getenv("DEFAULT_SHIFT_END", "18:30"))

    factory_sites: list[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv(
                "FACTORY_DEPOT_SITES",
                "FACTORY FACE,BEHALA DEPOT,NEWALIPUR DEPOT",
            )
        )
    )
    office_sites: list[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv(
                "OFFICE_SITES",
                "HO MAIN GATE (NEW),HO Back GATE,NEWALIPUR KHEMKA,Edu-Site,DUMDUM PARK",
            )
        )
    )

    factory_overtime_threshold: float = field(
        default_factory=lambda: _env_float("FACTORY_OT_HOURS", 9.0)
    )
    office_overtime_threshold: float = field(
        default_factory=lambda: _env_float("OFFICE_OT_HOURS", 8.5)
    )

    contamination_essl: float = field(default_factory=lambda: _env_float("ANOMALY_CONTAMINATION_ESSL", 0.05))
    contamination_mobile: float = field(default_factory=lambda: _env_float("ANOMALY_CONTAMINATION_MOBILE", 0.08))
    random_state: int = field(default_factory=lambda: _env_int("MODEL_RANDOM_STATE", 42))

    engagement_attendance_consistency: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_ATTENDANCE_CONSISTENCY", 0.25)
    )
    engagement_workhours_adherence: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_WORKHOURS_ADHERENCE", 0.20)
    )
    engagement_overtime_frequency: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_OVERTIME_FREQUENCY", 0.15)
    )
    engagement_presence_rate: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_PRESENCE_RATE", 0.20)
    )
    engagement_punctuality: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_PUNCTUALITY", 0.10)
    )
    engagement_cluster_stability: float = field(
        default_factory=lambda: _env_float("ENG_WEIGHT_CLUSTER_STABILITY", 0.10)
    )

    def __post_init__(self) -> None:
        self.raw_data_path = Path(os.getenv("RAW_DATA_PATH", self.project_root / "AttendanceRawData.xlsx"))
        self.sqlite_path = Path(os.getenv("SQLITE_PATH", self.project_root / "outputs" / "workforce_intelligence.db"))
        self.output_dir = Path(os.getenv("OUTPUT_DIR", self.project_root / "outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
