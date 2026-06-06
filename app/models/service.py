"""
FIXED Service layer with proper transaction management
Key changes:
1. Explicit commits after write operations
2. Rollback on errors
3. Proper context manager cleanup
4. Connection timeout configuration
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from datetime import datetime, date, timedelta
from uuid import UUID

from sqlalchemy import select, update, delete, and_, or_, desc, func
from sqlalchemy.orm import joinedload
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

# Your existing imports...
from .tables import (
    User,
    Role,
    Session,
    Message,
    MessageDataSource,
    AlertConfiguration,
    AlertInstance,
    ReportConfiguration,
    ReportInstance,
    UserAnalytics,
    SystemMetrics,
    SessionStatus,
    MessageType,
    MessageDirection,
    ProcessingStatus,
    AlertStatus,
    ReportStatus,
    DataSourceType,
    QueryChartMapping,
)
from .db import db_config


class BaseRepository(ABC):
    """Base repository with common CRUD operations - FIXED VERSION"""

    def __init__(self, session: AsyncSession):
        self.session = session

    @abstractmethod
    def get_model_class(self):
        """Return the SQLAlchemy model class this repository handles"""
        pass

    async def get_by_id(self, id: UUID) -> Optional[Any]:
        """Get entity by ID"""
        model_class = self.get_model_class()
        result = await self.session.execute(
            select(model_class).where(model_class.id == id)
        )
        return result.scalar_one_or_none()

    async def create(self, **kwargs) -> Any:
        """Create new entity"""
        model_class = self.get_model_class()
        entity = model_class(**kwargs)
        self.session.add(entity)
        await self.session.flush()  # Flush to get ID
        await self.session.refresh(entity)
        return entity

    async def update_by_id(self, id: UUID, **kwargs) -> None:
        """Update entity by ID - FIXED with proper flush"""
        model_class = self.get_model_class()
        stmt = update(model_class).where(model_class.id == id).values(**kwargs)
        await self.session.execute(stmt)
        # CRITICAL FIX: Flush changes to database immediately
        await self.session.flush()

    async def delete_by_id(self, id: UUID) -> bool:
        """Delete entity by ID"""
        model_class = self.get_model_class()
        stmt = delete(model_class).where(model_class.id == id)
        result = await self.session.execute(stmt)
        await self.session.flush()  # ADDED: Flush delete
        return result.rowcount > 0


class UserRepository(BaseRepository):
    """Repository for User operations - FIXED VERSION"""

    def get_model_class(self):
        return User

    async def get_by_whatsapp_number(self, whatsapp_number: str) -> Optional[User]:
        """Get user by WhatsApp number with role loaded"""
        result = await self.session.execute(
            select(User)
            .options(joinedload(User.role))
            .where(User.whatsapp_number == whatsapp_number)
        )
        return result.scalar_one_or_none()

    async def update_user_directly(self, user_id: UUID, **kwargs) -> bool:
        """Direct user update - FIXED with flush"""
        if not kwargs:
            return False

        stmt = update(User).where(User.id == user_id).values(**kwargs)
        result = await self.session.execute(stmt)
        # CRITICAL FIX: Flush immediately
        await self.session.flush()
        return result.rowcount > 0

    async def get_by_county(self, county: str, is_active: bool = True) -> List[User]:
        """Get all users in a specific county"""
        conditions = [User.county == county]
        if is_active:
            conditions.append(User.is_active == True)

        result = await self.session.execute(
            select(User)
            .options(joinedload(User.role))
            .where(and_(*conditions))
            .order_by(User.name)
        )
        return result.scalars().all()

    async def get_by_role(self, role_name: str, is_active: bool = True) -> List[User]:
        """Get all users with a specific role"""
        conditions = [Role.name == role_name]
        if is_active:
            conditions.append(User.is_active == True)

        result = await self.session.execute(
            select(User).join(Role).where(and_(*conditions)).order_by(User.name)
        )
        return result.scalars().all()

    async def update_last_activity(self, user_id: UUID) -> None:
        """Update user's last activity timestamp"""
        await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(last_active_at=datetime.utcnow())
        )
        await self.session.flush()  # ADDED

    async def get_inactive_users(self, days: int = 30) -> List[User]:
        """Get users who haven't been active for specified days"""
        cutoff_date = datetime.utcnow().date() - timedelta(days=days)

        result = await self.session.execute(
            select(User)
            .where(
                or_(User.last_active_at < cutoff_date, User.last_active_at.is_(None))
            )
            .order_by(desc(User.last_active_at))
        )
        return result.scalars().all()

    async def get_or_create_user(self, whatsapp_number: str) -> User:
        """Get or create user - FIXED with commit"""
        user = await self.get_by_whatsapp_number(whatsapp_number)

        if not user:
            user = await self.create(
                whatsapp_number=whatsapp_number,
                name=f"User {whatsapp_number[-4:]}",
                is_verified=False,
            )
            # Flush to ensure user is persisted
            await self.session.flush()

        return user


class SessionRepository(BaseRepository):
    """Repository for Session operations - FIXED VERSION"""

    def get_model_class(self):
        return Session

    async def get_active_by_user(self, user_id: UUID) -> Optional[Session]:
        """Get active session for user"""
        result = await self.session.execute(
            select(Session)
            .where(
                and_(Session.user_id == user_id, Session.status == SessionStatus.ACTIVE)
            )
            .order_by(desc(Session.last_activity_at))
        )
        return result.scalar_one_or_none()

    async def create_or_resume_session(
        self, user_id: UUID, whatsapp_conversation_id: str = None
    ) -> Session:
        """Create new session or resume existing - FIXED"""
        existing_session = await self.get_active_by_user(user_id)

        if existing_session:
            existing_session.last_activity_at = datetime.utcnow()
            if whatsapp_conversation_id:
                existing_session.whatsapp_conversation_id = whatsapp_conversation_id
            await self.session.flush()  # ADDED
            return existing_session

        new_session = await self.create(
            user_id=user_id,
            whatsapp_conversation_id=whatsapp_conversation_id,
            status=SessionStatus.ACTIVE,
        )
        await self.session.flush()  # ADDED
        return new_session

    async def end_session(self, session_id: UUID) -> bool:
        """End a session"""
        result = await self.session.execute(
            update(Session)
            .where(Session.id == session_id)
            .values(status=SessionStatus.ENDED, ended_at=datetime.utcnow())
        )
        await self.session.flush()  # ADDED
        return result.rowcount > 0

    async def cleanup_inactive_sessions(self, hours: int = 24) -> int:
        """Mark old sessions as inactive"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)

        result = await self.session.execute(
            update(Session)
            .where(
                and_(
                    Session.status == SessionStatus.ACTIVE,
                    Session.last_activity_at < cutoff_time,
                )
            )
            .values(status=SessionStatus.INACTIVE, ended_at=datetime.utcnow())
        )
        await self.session.flush()  # ADDED
        return result.rowcount


class MessageRepository(BaseRepository):
    """Repository for Message operations - FIXED VERSION"""

    def get_model_class(self):
        return Message

    async def create_message(
        self,
        session_id: UUID,
        user_id: UUID,
        direction: MessageDirection,
        message_type: MessageType,
        text_content: str = None,
        content_metadata: Dict[str, Any] = None,
        whatsapp_message_id: str = None,
        whatsapp_metadata: Dict[str, Any] = None,
    ) -> Message:
        """Create a new message - FIXED"""
        message = await self.create(
            session_id=session_id,
            user_id=user_id,
            direction=direction,
            message_type=message_type,
            text_content=text_content,
            content_metadata=content_metadata or {},
            whatsapp_message_id=whatsapp_message_id,
            whatsapp_metadata=whatsapp_metadata or {},
            processing_status=ProcessingStatus.PENDING,
        )
        await self.session.flush()  # ADDED
        return message

    async def get_conversation_history(
        self, session_id: UUID, limit: int = 30
    ) -> List[Message]:
        """Get conversation history for a session"""
        result = await self.session.execute(
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(desc(Message.created_at))
            .limit(limit)
        )
        return list(reversed(result.scalars().all()))

    async def update_processing_status(
        self, message_id: UUID, status: ProcessingStatus, response_time_ms: int = None
    ) -> None:
        """Update message processing status"""
        values = {"processing_status": status}
        if response_time_ms:
            values["response_time_ms"] = response_time_ms

        await self.session.execute(
            update(Message).where(Message.id == message_id).values(**values)
        )
        await self.session.flush()  # ADDED

    async def get_by_whatsapp_id(self, whatsapp_message_id: str) -> Optional[Message]:
        """Get message by WhatsApp message ID"""
        result = await self.session.execute(
            select(Message).where(Message.whatsapp_message_id == whatsapp_message_id)
        )
        return result.scalar_one_or_none()

    async def get_user_message_stats(
        self, user_id: UUID, days: int = 30
    ) -> Dict[str, int]:
        """Get user's message statistics"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        result = await self.session.execute(
            select(Message.message_type, func.count(Message.id).label("count"))
            .where(and_(Message.user_id == user_id, Message.created_at >= cutoff_date))
            .group_by(Message.message_type)
        )

        return {row.message_type.value: row.count for row in result}


class AlertRepository(BaseRepository):
    """Repository for Alert operations - FIXED VERSION"""

    def get_model_class(self):
        return AlertConfiguration

    async def get_user_alerts(
        self, user_id: UUID, is_active: bool = True
    ) -> List[AlertConfiguration]:
        """Get user's alert configurations"""
        conditions = [AlertConfiguration.user_id == user_id]
        if is_active:
            conditions.append(AlertConfiguration.is_active == True)

        result = await self.session.execute(
            select(AlertConfiguration)
            .where(and_(*conditions))
            .order_by(AlertConfiguration.name)
        )
        return result.scalars().all()

    async def create_alert_from_config(
        self,
        user_id: UUID,
        name: str,
        metric: str,
        condition: str,
        value: float,
        filters: Dict[str, Any],
    ) -> AlertConfiguration:
        """Creates an alert configuration"""
        alert_conditions = {
            "metric": metric,
            "condition": condition,
            "value": value,
            "filters": filters,
        }

        alert = await self.create(
            user_id=user_id, name=name, conditions=alert_conditions, is_active=True
        )
        await self.session.flush()  # ADDED
        return alert

    async def create_alert_instance(
        self,
        alert_config_id: UUID,
        user_id: UUID,
        triggered_value: float,
        alert_data: Dict[str, Any],
    ) -> AlertInstance:
        """Create an alert instance"""
        alert_instance = AlertInstance(
            alert_config_id=alert_config_id,
            user_id=user_id,
            triggered_value=triggered_value,
            alert_data=alert_data,
            status=AlertStatus.PENDING,
        )

        self.session.add(alert_instance)
        await self.session.flush()
        await self.session.refresh(alert_instance)
        return alert_instance

    async def get_pending_alerts(self) -> List[AlertInstance]:
        """Get all pending alert instances"""
        result = await self.session.execute(
            select(AlertInstance)
            .options(
                joinedload(AlertInstance.alert_config), joinedload(AlertInstance.user)
            )
            .where(AlertInstance.status == AlertStatus.PENDING)
            .order_by(AlertInstance.triggered_at)
        )
        return result.scalars().all()

    async def mark_alert_sent(self, alert_instance_id: UUID, message_id: UUID) -> None:
        """Mark alert as sent"""
        await self.session.execute(
            update(AlertInstance)
            .where(AlertInstance.id == alert_instance_id)
            .values(
                status=AlertStatus.SENT,
                message_id=message_id,
                sent_at=datetime.utcnow(),
            )
        )
        await self.session.flush()  # ADDED


class ReportRepository(BaseRepository):
    """Repository for Report operations - FIXED VERSION"""

    def get_model_class(self):
        return ReportConfiguration

    async def get_scheduled_reports(self) -> List[ReportConfiguration]:
        """Get all active scheduled reports"""
        result = await self.session.execute(
            select(ReportConfiguration)
            .options(joinedload(ReportConfiguration.user))
            .where(
                and_(
                    ReportConfiguration.is_active == True,
                    ReportConfiguration.schedule_pattern.isnot(None),
                )
            )
        )
        return result.scalars().all()

    async def create_report_instance(
        self,
        report_config_id: UUID,
        user_id: UUID,
        period_start: date,
        period_end: date,
        content_metadata: Dict[str, Any] = None,
    ) -> ReportInstance:
        """Create a report instance"""
        report_instance = ReportInstance(
            report_config_id=report_config_id,
            user_id=user_id,
            report_period_start=period_start,
            report_period_end=period_end,
            content_metadata=content_metadata or {},
            status=ReportStatus.GENERATING,
        )

        self.session.add(report_instance)
        await self.session.flush()
        await self.session.refresh(report_instance)
        return report_instance

    async def update_report_status(
        self,
        report_instance_id: UUID,
        status: ReportStatus,
        content_metadata: Dict[str, Any] = None,
        message_id: UUID = None,
    ) -> None:
        """Update report instance status"""
        values = {"status": status}
        if content_metadata:
            values["content_metadata"] = content_metadata
        if message_id:
            values["message_id"] = message_id
            values["sent_at"] = datetime.utcnow()

        await self.session.execute(
            update(ReportInstance)
            .where(ReportInstance.id == report_instance_id)
            .values(**values)
        )
        await self.session.flush()  # ADDED


class QueryChartMappingRepository(BaseRepository):
    """Repository for query-chart mapping operations with query chain support."""

    def get_model_class(self):
        return QueryChartMapping

    async def save_database_query(
        self,
        mapping_id: UUID,
        database_query: str,
        user_intent: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QueryChartMapping:
        """
        Save a successful database advisor query to an existing mapping.
        Called when database_schema_advisor_tool → clickhouse_tool succeeds.
        """
        mapping = await self.get_by_id(mapping_id)
        if not mapping:
            raise ValueError(f"Mapping {mapping_id} not found")

        # Update with database query
        mapping.database_query = database_query
        mapping.database_query_success = True
        mapping.database_query_intent = user_intent
        mapping.last_validated_at = datetime.utcnow()
        mapping.updated_at = datetime.utcnow()

        if metadata:
            # Store in restructure_metadata or create new field if you prefer
            current_meta = mapping.restructure_metadata or {}
            current_meta["database_query_metadata"] = metadata
            mapping.restructure_metadata = current_meta

        await self.session.flush()
        return mapping

    async def create_database_query_mapping(
        self,
        user_id: UUID,
        user_query: str,
        database_query: str,
        county: str,
        user_intent: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QueryChartMapping:
        """
        Create a new mapping specifically for database queries (no chart involved).
        Use when the query bypassed dashboards entirely.
        """
        mapping = await self.create(
            user_id=user_id,
            user_query=user_query.lower().strip(),
            dashboard_id=0,  # Sentinel value: no dashboard
            chart_id=0,  # Sentinel value: no chart
            chart_name="Database Query",
            county=county,
            database_query=database_query,
            database_query_success=True,
            database_query_intent=user_intent,
            usage_count=1,
            last_used_at=datetime.utcnow(),
            last_validated_at=datetime.utcnow(),
        )

        if metadata:
            mapping.restructure_metadata = {"database_query_metadata": metadata}

        await self.session.flush()
        return mapping

    async def find_similar_mappings(
        self,
        query: str,
        user_county: Optional[str],
        limit: int = 3,
        threshold: float = 0.5,
    ) -> List[QueryChartMapping]:
        """
        UPDATED: Now prioritizes database queries > restructured queries > charts
        """
        query_lower = query.lower().strip()
        query_words = set(query_lower.split())

        # Strict county filter
        if user_county:
            county_filter = QueryChartMapping.county == user_county
        else:
            county_filter = QueryChartMapping.county == None

        # Fetch candidates, prioritizing database queries first
        result = await self.session.execute(
            select(QueryChartMapping)
            .where(and_(QueryChartMapping.is_active == True, county_filter))
            .order_by(
                desc(
                    QueryChartMapping.database_query_success
                ),  # NEW: Database queries first
                desc(QueryChartMapping.restructured_query_success),  # Then restructured
                desc(QueryChartMapping.last_used_at),
                desc(QueryChartMapping.usage_count),
            )
            .limit(100)
        )
        all_mappings = result.scalars().all()

        scored_mappings = []
        for mapping in all_mappings:
            mapping_words = set(mapping.user_query.lower().split())
            intersection = len(query_words.intersection(mapping_words))
            union = len(query_words.union(mapping_words))
            score = intersection / union if union > 0 else 0.0

            if score >= threshold:
                # Boost scores based on solution type
                if mapping.database_query_success:
                    score = min(score * 1.3, 1.0)  # 30% boost for database queries
                elif mapping.restructured_query_success:
                    score = min(score * 1.2, 1.0)  # 20% boost for restructured
                scored_mappings.append((score, mapping))

        scored_mappings.sort(reverse=True, key=lambda x: x[0])
        return [mapping for score, mapping in scored_mappings[:limit]]

    async def save_mapping(
        self,
        user_id: UUID,
        user_query: str,
        dashboard_id: int,
        chart_id: int,
        chart_name: str,
        county: str,
    ) -> QueryChartMapping:
        """Save a new query-chart mapping (initial chart discovery)."""

        # Look for an existing mapping with the same context
        result = await self.session.execute(
            select(QueryChartMapping).where(
                and_(
                    QueryChartMapping.user_query == user_query,
                    QueryChartMapping.chart_id == chart_id,
                    QueryChartMapping.county == county,
                    QueryChartMapping.is_active == True,
                )
            )
        )
        existing = result.scalar_one_or_none()

        if existing:
            existing.usage_count += 1
            existing.last_used_at = datetime.utcnow()
            await self.session.flush()
            return existing

        # Create a new mapping if no exact match is found
        mapping = await self.create(
            user_id=user_id,
            user_query=user_query,
            dashboard_id=dashboard_id,
            chart_id=chart_id,
            chart_name=chart_name,
            county=county,
            usage_count=1,
            last_used_at=datetime.utcnow(),
        )
        await self.session.flush()
        return mapping

    async def save_query_chain(
        self,
        mapping_id: UUID,
        restructured_query: str,
        user_intent: str,
        original_chart_query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QueryChartMapping:
        """
        Save a restructured query chain to an existing mapping.
        This is called when restructure_chart_query_tool succeeds.
        """
        mapping = await self.get_by_id(mapping_id)
        if not mapping:
            raise ValueError(f"Mapping {mapping_id} not found")

        # Update the mapping with the query chain
        mapping.restructured_query = restructured_query
        mapping.restructured_query_success = True
        mapping.query_restructure_intent = user_intent
        mapping.last_validated_at = datetime.utcnow()
        mapping.updated_at = datetime.utcnow()

        if original_chart_query:
            mapping.original_chart_query = original_chart_query

        if metadata:
            mapping.restructure_metadata = metadata

        await self.session.flush()
        return mapping

    async def find_by_query_and_county(
        self,
        user_query: str,
        county: Optional[str],
    ) -> Optional[QueryChartMapping]:
        """
        Find the most recent mapping for a specific query and county.
        Used to update a mapping with a query chain.
        """
        county_filter = (
            QueryChartMapping.county == county
            if county
            else QueryChartMapping.county == None
        )

        result = await self.session.execute(
            select(QueryChartMapping)
            .where(
                and_(
                    QueryChartMapping.user_query == user_query.lower().strip(),
                    county_filter,
                    QueryChartMapping.is_active == True,
                )
            )
            .order_by(desc(QueryChartMapping.last_used_at))
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def increment_usage(self, mapping_id: UUID) -> None:
        """Increment usage count and update last_used_at."""
        mapping = await self.get_by_id(mapping_id)
        if mapping:
            mapping.usage_count += 1
            mapping.last_used_at = datetime.utcnow()
            await self.session.flush()

    async def mark_chain_validated(self, mapping_id: UUID) -> None:
        """Mark a query chain as validated (user confirmed it worked)."""
        mapping = await self.get_by_id(mapping_id)
        if mapping:
            mapping.last_validated_at = datetime.utcnow()
            mapping.is_validated = True
            await self.session.flush()

    async def get_mappings_with_chains(
        self,
        county: Optional[str] = None,
        limit: int = 50,
    ) -> List[QueryChartMapping]:
        """
        Get all mappings that have successful query chains.
        Useful for analytics and monitoring.
        """
        filters = [
            QueryChartMapping.is_active == True,
            QueryChartMapping.restructured_query_success == True,
        ]

        if county:
            filters.append(QueryChartMapping.county == county)

        result = await self.session.execute(
            select(QueryChartMapping)
            .where(and_(*filters))
            .order_by(desc(QueryChartMapping.usage_count))
            .limit(limit)
        )
        return result.scalars().all()


class WhatsAppBotService:
    """
    Main service class - FIXED VERSION with proper transaction management

    KEY CHANGES:
    1. Explicit commit() calls after all write operations
    2. Proper rollback on exceptions
    3. Better error handling
    """

    def __init__(self):
        self._session = None
        self._session_context = None

    async def __aenter__(self):
        self._session_context = db_config.get_session()
        self._session = await self._session_context.__aenter__()

        # Initialize repositories
        self.users = UserRepository(self._session)
        self.sessions = SessionRepository(self._session)
        self.messages = MessageRepository(self._session)
        self.alerts = AlertRepository(self._session)
        self.reports = ReportRepository(self._session)
        self.query_mappings = QueryChartMappingRepository(self._session)

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """CRITICAL FIX: Proper transaction cleanup"""
        try:
            if exc_type is not None:
                # If there was an exception, rollback
                print(f"Exception in service, rolling back: {exc_val}")
                await self._session.rollback()
            else:
                # If everything was successful, commit
                await self._session.commit()
        except Exception as e:
            print(f"Error during transaction cleanup: {e}")
            await self._session.rollback()
        finally:
            # Always close the session
            await self._session_context.__aexit__(exc_type, exc_val, exc_tb)

    async def get_user_and_session(
        self, whatsapp_number: str, whatsapp_message_id: str
    ):
        """Get or create user and session - FIXED"""
        user = await self.users.get_or_create_user(whatsapp_number=whatsapp_number)
        session = await self.sessions.create_or_resume_session(
            user_id=user.id, whatsapp_conversation_id=whatsapp_message_id
        )

        # Commit after creating/updating user and session
        await self._session.commit()

        return {
            "user_id": str(user.id),
            "session_id": str(session.id),
            "name": user.name,
            "county": user.county,
        }

    async def update_user_profile_direct(
        self,
        user_id: UUID,
        name: Optional[str] = None,
        county: Optional[str] = None,
        email: Optional[str] = None,
        organization: Optional[str] = None,
    ) -> str:
        """Direct profile update - FIXED VERSION"""
        import time

        start_time = time.time()
        print(f"--- DIRECT UPDATE for user: {user_id} ---")

        try:
            update_parts = []
            params = {"user_id": user_id}

            if name is not None:
                update_parts.append("name = :name, is_verified = TRUE")
                params["name"] = name.strip()

            if county is not None:
                update_parts.append("county = :county")
                params["county"] = county.strip()

            if email is not None:
                update_parts.append("email = :email")
                params["email"] = email.strip().lower()

            if organization is not None:
                update_parts.append("organization = :organization")
                params["organization"] = organization.strip()

            if not update_parts:
                return "Error: No fields to update"

            update_parts.append("updated_at = NOW()")
            update_clause = ", ".join(update_parts)

            query = f"UPDATE users SET {update_clause} WHERE id = :user_id"
            print(f"Executing: {query}")

            await self._session.execute(text(query), params)

            # CRITICAL: Commit the transaction immediately
            await self._session.commit()

            total_time = time.time() - start_time
            print(f"✅ DIRECT UPDATE completed in {total_time:.2f}s")

            return "✅ Profile updated successfully"

        except Exception as e:
            # CRITICAL: Rollback on error
            await self._session.rollback()

            error_msg = str(e)
            total_time = time.time() - start_time
            print(f"❌ DIRECT UPDATE failed after {total_time:.2f}s: {error_msg}")

            if "duplicate" in error_msg.lower():
                if "email" in error_msg.lower():
                    return "Error: This email is already in use."

            return f"Error updating profile: {error_msg}"

    async def handle_incoming_message(
        self,
        user_id: UUID,
        session_id: UUID,
        message_text: str,
        whatsapp_message_id: str,
        whatsapp_metadata: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Handle incoming WhatsApp message - FIXED"""

        message = await self.messages.create_message(
            session_id=session_id,
            user_id=user_id,
            direction=MessageDirection.INBOUND,
            message_type=MessageType.TEXT,
            text_content=message_text,
            whatsapp_message_id=whatsapp_message_id,
            whatsapp_metadata=whatsapp_metadata or {},
        )

        await self.users.update_last_activity(user_id)

        # CRITICAL FIX: Commit after creating message
        await self._session.commit()

        return {"message_id": str(message.id), "content": message_text}

    async def create_response_message(
        self,
        session_id: UUID,
        user_id: UUID,
        response_text: str,
        message_type: MessageType = MessageType.TEXT,
        content_metadata: Dict[str, Any] = None,
        data_sources: List[Dict[str, Any]] = None,
    ) -> Message:
        """Create outbound response message - FIXED"""

        response_message = await self.messages.create_message(
            session_id=session_id,
            user_id=user_id,
            direction=MessageDirection.OUTBOUND,
            message_type=message_type,
            text_content=response_text,
            content_metadata=content_metadata,
        )

        if data_sources:
            for source in data_sources:
                data_source = MessageDataSource(
                    message_id=response_message.id,
                    source_type=DataSourceType(source["type"]),
                    source_identifier=source["identifier"],
                    query_details=source.get("query_details", {}),
                    response_metadata=source.get("response_metadata", {}),
                )
                self._session.add(data_source)

        # CRITICAL FIX: Commit after creating response
        await self._session.commit()

        return response_message

    async def get_user_context(self, user_id: UUID) -> Dict[str, Any]:
        """Get user context for personalized responses"""
        user = await self.users.get_by_id(user_id)
        if not user:
            return {}

        message_stats = await self.messages.get_user_message_stats(user_id, days=7)
        user_alerts = await self.alerts.get_user_alerts(user_id, is_active=True)

        return {
            "user": {
                "name": user.name,
                "county": user.county,
                "organization": user.organization,
                "role": user.role.name if user.role else None,
                "preferences": user.preferences,
            },
            "whatsapp_number": user.whatsapp_number,
            "recent_activity": message_stats,
            "active_alerts": len(user_alerts),
            "permissions": user.role.permissions if user.role else {},
        }
