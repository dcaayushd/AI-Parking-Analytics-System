from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class CameraORM(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    site_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    stream_uri: Mapped[str | None] = mapped_column(Text)
    calibration_version: Mapped[str | None] = mapped_column(String(120))
    frame_width: Mapped[float | None] = mapped_column(Float)
    frame_height: Mapped[float | None] = mapped_column(Float)
    reference_image_uri: Mapped[str | None] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ParkingSlotORM(Base):
    __tablename__ = "parking_slots"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    site_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    zone_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    slot_type: Mapped[str] = mapped_column(String(80), default="standard", nullable=False)
    polygon: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    layout_version: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class SlotOccupancyStateORM(Base):
    __tablename__ = "slot_occupancy_states"

    slot_id: Mapped[str] = mapped_column(
        ForeignKey("parking_slots.id"),
        primary_key=True,
    )
    state: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True, nullable=False)
    layout_version: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(120), nullable=False)
    trace_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    evidence_uri: Mapped[str | None] = mapped_column(Text)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    slot: Mapped[ParkingSlotORM] = relationship()
    camera: Mapped[CameraORM] = relationship()


class OccupancyEventORM(Base):
    __tablename__ = "occupancy_events"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    slot_id: Mapped[str] = mapped_column(ForeignKey("parking_slots.id"), index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    previous_state: Mapped[str] = mapped_column(String(40), nullable=False)
    next_state: Mapped[str] = mapped_column(String(40), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    trace_id: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    evidence_uri: Mapped[str | None] = mapped_column(Text)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    slot: Mapped[ParkingSlotORM] = relationship()


class EventFeedbackORM(Base):
    __tablename__ = "event_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        ForeignKey("occupancy_events.id"),
        index=True,
        nullable=False,
    )
    reviewer_id: Mapped[str] = mapped_column(String(120), nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    correction: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    event: Mapped[OccupancyEventORM] = relationship()


class VehicleTrackORM(Base):
    __tablename__ = "vehicle_tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True, nullable=False)
    class_name: Mapped[str] = mapped_column(String(80), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    center_x: Mapped[float] = mapped_column(Float, nullable=False)
    center_y: Mapped[float] = mapped_column(Float, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)


class AnalyticsSnapshotORM(Base):
    __tablename__ = "analytics_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    occupied_slots: Mapped[int] = mapped_column(Integer, nullable=False)
    total_slots: Mapped[int] = mapped_column(Integer, nullable=False)
    utilization_rate: Mapped[float] = mapped_column(Float, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class IllegalParkingEventORM(Base):
    __tablename__ = "illegal_parking_events"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True, nullable=False)
    class_name: Mapped[str] = mapped_column(String(80), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
