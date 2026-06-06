"""
UHC WhatsApp AI Data Analyst - SQLAlchemy Models
Database: PostgreSQL with JSONB support
ORM: SQLAlchemy
"""

from datetime import datetime, date
from typing import Optional, Dict, Any, List
from uuid import uuid4
import enum

from sqlalchemy import (
    String,
    Integer,
    Boolean,
    DateTime,
    Date,
    Text,
    Numeric,
    ForeignKey,
    UniqueConstraint,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    """Base class for all models"""

    pass


class MessageDirection(enum.Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class MessageType(enum.Enum):
    TEXT = "text"
    IMAGE = "image"
    DOCUMENT = "document"
    CHART = "chart"
    ALERT = "alert"
    REPORT = "report"


class ProcessingStatus(enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SessionStatus(enum.Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    ENDED = "ended"


class AlertStatus(enum.Enum):
    PENDING = "pending"
    SENT = "sent"
    DELIVERED = "delivered"
    ACKNOWLEDGED = "acknowledged"


class ReportStatus(enum.Enum):
    GENERATING = "generating"
    READY = "ready"
    SENT = "sent"
    FAILED = "failed"


class DataSourceType(enum.Enum):
    CLICKHOUSE = "clickhouse"
    SUPERSET = "superset"
    PROGRAM_REPORTS = "program_reports"


# Manage user roles
class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    permissions: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    users: Mapped[List["User"]] = relationship("User", back_populates="role")

    def __repr__(self) -> str:
        return f"<Role(name='{self.name}')>"


class User(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    whatsapp_number: Mapped[str] = mapped_column(
        String(20), unique=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(100), unique=True)
    role_id: Mapped[Optional[int]] = mapped_column(ForeignKey("roles.id"))

    # Geographic/Organizational context
    county: Mapped[Optional[str]] = mapped_column(String(50))
    organization: Mapped[Optional[str]] = mapped_column(String(100))

    # JSON fields for flexibility
    preferences: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    whatsapp_metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    # Status fields
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    last_active_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    role: Mapped[Optional["Role"]] = relationship("Role", back_populates="users")
    sessions: Mapped[List["Session"]] = relationship("Session", back_populates="user")
    messages: Mapped[List["Message"]] = relationship("Message", back_populates="user")
    alert_configurations: Mapped[List["AlertConfiguration"]] = relationship(
        "AlertConfiguration", back_populates="user"
    )
    alert_instances: Mapped[List["AlertInstance"]] = relationship(
        "AlertInstance", back_populates="user"
    )
    report_configurations: Mapped[List["ReportConfiguration"]] = relationship(
        "ReportConfiguration", back_populates="user"
    )
    report_instances: Mapped[List["ReportInstance"]] = relationship(
        "ReportInstance", back_populates="user"
    )
    analytics: Mapped[List["UserAnalytics"]] = relationship(
        "UserAnalytics", back_populates="user"
    )

    # Indexes
    __table_args__ = (
        Index("idx_users_whatsapp", "whatsapp_number"),
        Index("idx_users_county", "county"),
        Index("idx_users_active", "is_active", "last_active_at"),
    )

    def __repr__(self) -> str:
        return f"<User(whatsapp_number='{self.whatsapp_number}', name='{self.name}')>"


# Session & Conversation Management
class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    whatsapp_conversation_id: Mapped[Optional[str]] = mapped_column(String(100))

    # Session state
    status: Mapped[SessionStatus] = mapped_column(default=SessionStatus.ACTIVE)
    context: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_activity_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    user: Mapped["User"] = relationship("User", back_populates="sessions")
    messages: Mapped[List["Message"]] = relationship(
        "Message", back_populates="session"
    )

    __table_args__ = (
        Index("idx_sessions_user_status", "user_id", "status"),
        Index("idx_sessions_activity", "last_activity_at"),
    )

    def __repr__(self) -> str:
        return f"<Session(id='{self.id}', status='{self.status.value}')>"


# Messaging management
class Message(Base):
    __tablename__ = "messages"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    session_id: Mapped[UUID] = mapped_column(ForeignKey("sessions.id"))
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Message basics
    direction: Mapped[MessageDirection] = mapped_column(nullable=False)
    message_type: Mapped[MessageType] = mapped_column(nullable=False)
    text_content: Mapped[Optional[str]] = mapped_column(Text)

    # Flexible content metadata
    content_metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    # WhatsApp specific
    whatsapp_message_id: Mapped[Optional[str]] = mapped_column(String(100), unique=True)
    whatsapp_metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    # Processing tracking
    processing_status: Mapped[ProcessingStatus] = mapped_column(
        default=ProcessingStatus.PENDING
    )
    response_time_ms: Mapped[Optional[int]] = mapped_column(Integer)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    delivered_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    read_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    session: Mapped["Session"] = relationship("Session", back_populates="messages")
    user: Mapped["User"] = relationship("User", back_populates="messages")
    data_sources: Mapped[List["MessageDataSource"]] = relationship(
        "MessageDataSource", back_populates="message"
    )
    alert_instances: Mapped[List["AlertInstance"]] = relationship(
        "AlertInstance", back_populates="message"
    )
    report_instances: Mapped[List["ReportInstance"]] = relationship(
        "ReportInstance", back_populates="message"
    )

    __table_args__ = (
        Index("idx_messages_session", "session_id", "created_at"),
        Index("idx_messages_user_type", "user_id", "message_type", "created_at"),
        Index("idx_messages_whatsapp_id", "whatsapp_message_id"),
    )

    def __repr__(self) -> str:
        return f"<Message(id='{self.id}', type='{self.message_type.value}', direction='{self.direction.value}')>"


# Message data source tracking
class MessageDataSource(Base):
    __tablename__ = "message_data_sources"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    message_id: Mapped[UUID] = mapped_column(ForeignKey("messages.id"))

    # Data source info
    source_type: Mapped[DataSourceType] = mapped_column(nullable=False)
    source_identifier: Mapped[str] = mapped_column(String(200), nullable=False)

    # Query/request details
    query_details: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    response_metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    message: Mapped["Message"] = relationship("Message", back_populates="data_sources")

    def __repr__(self) -> str:
        return f"<MessageDataSource(source_type='{self.source_type.value}', identifier='{self.source_identifier}')>"


# Alerts & Notifications
class AlertConfiguration(Base):
    __tablename__ = "alert_configurations"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Alert definition
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    conditions: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)

    # Settings
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    frequency: Mapped[str] = mapped_column(String(20), default="immediate")

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    user: Mapped["User"] = relationship("User", back_populates="alert_configurations")
    instances: Mapped[List["AlertInstance"]] = relationship(
        "AlertInstance", back_populates="alert_config"
    )

    __table_args__ = (Index("idx_alerts_user_active", "user_id", "is_active"),)

    def __repr__(self) -> str:
        return f"<AlertConfiguration(name='{self.name}', active={self.is_active})>"


class AlertInstance(Base):
    __tablename__ = "alert_instances"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    alert_config_id: Mapped[UUID] = mapped_column(ForeignKey("alert_configurations.id"))
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Alert details
    triggered_value: Mapped[Optional[float]] = mapped_column(Numeric(10, 2))
    alert_data: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)

    # Status tracking
    status: Mapped[AlertStatus] = mapped_column(default=AlertStatus.PENDING)
    message_id: Mapped[Optional[UUID]] = mapped_column(ForeignKey("messages.id"))

    # Timestamps
    triggered_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    alert_config: Mapped["AlertConfiguration"] = relationship(
        "AlertConfiguration", back_populates="instances"
    )
    user: Mapped["User"] = relationship("User", back_populates="alert_instances")
    message: Mapped[Optional["Message"]] = relationship(
        "Message", back_populates="alert_instances"
    )

    __table_args__ = (Index("idx_alert_instances_status", "status", "triggered_at"),)

    def __repr__(self) -> str:
        return f"<AlertInstance(id='{self.id}', status='{self.status.value}')>"


# Reports management
class ReportConfiguration(Base):
    __tablename__ = "report_configurations"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Report definition
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    report_type: Mapped[str] = mapped_column(String(20), nullable=False)

    # Report parameters
    parameters: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    # Scheduling
    schedule_pattern: Mapped[Optional[str]] = mapped_column(String(50))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    user: Mapped["User"] = relationship("User", back_populates="report_configurations")
    instances: Mapped[List["ReportInstance"]] = relationship(
        "ReportInstance", back_populates="report_config"
    )

    __table_args__ = (Index("idx_reports_user_active", "user_id", "is_active"),)

    def __repr__(self) -> str:
        return f"<ReportConfiguration(name='{self.name}', type='{self.report_type}')>"


class ReportInstance(Base):
    __tablename__ = "report_instances"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    report_config_id: Mapped[UUID] = mapped_column(
        ForeignKey("report_configurations.id")
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Report details
    report_period_start: Mapped[date] = mapped_column(Date, nullable=False)
    report_period_end: Mapped[date] = mapped_column(Date, nullable=False)

    # Generated content
    content_metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    # Status tracking
    status: Mapped[ReportStatus] = mapped_column(default=ReportStatus.GENERATING)
    message_id: Mapped[Optional[UUID]] = mapped_column(ForeignKey("messages.id"))

    # Timestamps
    generated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    report_config: Mapped["ReportConfiguration"] = relationship(
        "ReportConfiguration", back_populates="instances"
    )
    user: Mapped["User"] = relationship("User", back_populates="report_instances")
    message: Mapped[Optional["Message"]] = relationship(
        "Message", back_populates="report_instances"
    )

    def __repr__(self) -> str:
        return f"<ReportInstance(id='{self.id}', status='{self.status.value}')>"


# Analytics & Audit
class UserAnalytics(Base):
    __tablename__ = "user_analytics"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))

    # Activity metrics
    date: Mapped[date] = mapped_column(Date, nullable=False)
    messages_sent: Mapped[int] = mapped_column(Integer, default=0)
    queries_made: Mapped[int] = mapped_column(Integer, default=0)
    reports_requested: Mapped[int] = mapped_column(Integer, default=0)
    alerts_received: Mapped[int] = mapped_column(Integer, default=0)

    # Usage patterns
    activity_details: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    user: Mapped["User"] = relationship("User", back_populates="analytics")

    __table_args__ = (
        UniqueConstraint("user_id", "date", name="uq_user_analytics_user_date"),
        Index("idx_user_analytics_date", "user_id", "date"),
    )

    def __repr__(self) -> str:
        return f"<UserAnalytics(user_id='{self.user_id}', date='{self.date}')>"


class SystemMetrics(Base):
    __tablename__ = "system_metrics"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )

    # Performance metrics
    timestamp: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    metric_type: Mapped[str] = mapped_column(String(50), nullable=False)
    metric_value: Mapped[float] = mapped_column(Numeric(10, 4), nullable=False)

    # Context
    context: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)

    __table_args__ = (
        Index("idx_system_metrics_type_time", "metric_type", "timestamp"),
    )

    def __repr__(self) -> str:
        return f"<SystemMetrics(type='{self.metric_type}', value={self.metric_value})>"


class QueryChartMapping(Base):
    """
    Enhanced mapping that stores both the original chart reference
    AND any successful query restructuring, creating a 'chain' of solutions.
    """

    __tablename__ = "query_chart_mappings"

    id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid4
    )

    # ===== ORIGINAL FIELDS =====
    # The user's original query
    user_query: Mapped[str] = mapped_column(Text, nullable=False)
    user_query_embedding: Mapped[Optional[List[float]]] = mapped_column(JSONB)

    # The chart they confirmed
    dashboard_id: Mapped[int] = mapped_column(Integer, nullable=False)
    chart_id: Mapped[int] = mapped_column(Integer, nullable=False)
    chart_name: Mapped[str] = mapped_column(String(200), nullable=False)
    county: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    # ===== NEW FIELDS FOR QUERY CHAIN =====
    # Store the restructured query if the original chart wasn't sufficient
    restructured_query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Track if the restructured query successfully answered the user's need
    restructured_query_success: Mapped[bool] = mapped_column(Boolean, default=False)

    # Store the user's intent that triggered restructuring (e.g., "by subcounty", "monthly trend")
    query_restructure_intent: Mapped[Optional[str]] = mapped_column(
        String(200), nullable=True
    )

    # Track the original SQL from the chart (for reference and debugging)
    original_chart_query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Store metadata about the restructuring (for analytics and debugging)
    restructure_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSONB, nullable=True
    )

    # Track when the query chain was last validated as working
    last_validated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True
    )

    # ===== EXISTING METADATA =====
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Numeric(3, 2), default=1.0)
    usage_count: Mapped[int] = mapped_column(Integer, default=1)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    # Validation
    is_validated: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    database_query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    database_query_success: Mapped[bool] = mapped_column(Boolean, default=False)
    database_query_intent: Mapped[Optional[str]] = mapped_column(
        String(200), nullable=True
    )

    # Relationships
    user: Mapped["User"] = relationship("User")

    # ===== ENHANCED INDEXES =====
    __table_args__ = (
        Index("idx_query_chart_user_query", "user_query"),
        Index("idx_query_chart_chart_id", "chart_id"),
        Index("idx_query_chart_active", "is_active"),
        Index("idx_query_chart_restructured", "restructured_query_success"),  # New
        Index("idx_query_chart_database", "database_query_success"),
        Index("idx_query_chart_county", "county"),  # New
    )

    def __repr__(self) -> str:
        chain_status = " [+restructured]" if self.restructured_query else ""
        return f"<QueryChartMapping(query='{self.user_query[:30]}...', chart='{self.chart_name}'{chain_status})>"

    def has_query_chain(self) -> bool:
        """Check if this mapping has a successful query chain."""
        return bool(self.restructured_query and self.restructured_query_success)

    def get_best_query(self) -> str:
        """Return the best query to use - restructured if available, otherwise indicate chart."""
        if self.has_query_chain():
            return self.restructured_query
        return f"USE_CHART_{self.chart_id}"

    def has_database_query(self) -> bool:
        """Check if this mapping has a successful database query."""
        return bool(self.database_query and self.database_query_success)

    def get_best_solution(self) -> dict:
        """
        Return the best solution for this query in priority order:
        1. Database query (most specific)
        2. Restructured chart query (more specific than raw chart)
        3. Raw chart (fallback)
        """
        if self.has_database_query():
            return {"type": "database_query", "query": self.database_query}
        elif self.has_query_chain():
            return {"type": "restructured_query", "query": self.restructured_query}
        else:
            return {"type": "chart", "chart_id": self.chart_id}
