from typing import TypedDict, Annotated, Sequence, Dict, Any, List
import operator
from uuid import UUID
import re
import time

from datetime import datetime
from html import unescape
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    ToolMessage,
    SystemMessage,
    AIMessage,
)
from langgraph.graph import StateGraph, END
from .tools import all_tools
from .ai import llm
from app.models.service import WhatsAppBotService
import json


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    user_context: Dict[str, Any]


class PHCAgent:

    def __init__(self):
        self.llm = llm
        # Filter out save_query_chart_mapping_tool - agent doesn't need it

        self.model = self.llm.bind_tools(all_tools)
        self.graph = self.build_graph()

        # Pre-warm the LLM object (instantiates ChatOpenAI eagerly so first
        # request doesn't pay the cold-start price).
        try:
            from .ai import get_llm
            _ = get_llm()
            print("✅ LLM model object pre-warmed.")
        except Exception as e:
            print(f"⚠️ Could not pre-warm LLM: {e}")

    def should_continue(self, state: AgentState):
        last_msg = state["messages"][-1]
        has_tool_calls = bool(getattr(last_msg, 'tool_calls', None))
        print(f"--- should_continue: last_message type={type(last_msg).__name__}, has_tool_calls={has_tool_calls} ---")
        if not has_tool_calls:
            return "end"
        return "continue"

    def call_model(self, state: AgentState):
        try:
            messages = state["messages"]
            llm_start = time.time()
            response = self.model.invoke(messages)
            llm_elapsed = time.time() - llm_start
            print(f"   ⏱️ LLM call took {llm_elapsed:.2f}s")
            print(f"   Response type: {type(response).__name__}")
            print(f"   Has tool_calls: {bool(getattr(response, 'tool_calls', None))}")
            if hasattr(response, 'tool_calls') and response.tool_calls:
                print(f"   Tool calls: {[tc['name'] for tc in response.tool_calls]}")
            print(f"   Content length: {len(response.content) if hasattr(response, 'content') and response.content else 0}")
            
            # Check if response is too short and needs expansion
            # BUT: Don't expand if the response has tool calls - that's expected during tool execution
            content = response.content if hasattr(response, 'content') and response.content else ""
            has_tool_calls = bool(getattr(response, 'tool_calls', None))
            
            if len(content) < 300 and not has_tool_calls and not content.startswith("I apologize") and not content.startswith("I'm sorry"):
                print(f"   ⚠️ Response too short ({len(content)} chars) and no tool calls, requesting expansion...")
                # Add a follow-up message to expand the response with MORE DATA, not fluff
                expansion_prompt = (
                    "Your response was too brief. Expand it by adding:\n"
                    "1. A complete markdown table showing ALL data values retrieved\n"
                    "2. More bullet points of key findings with specific numbers\n"
                    "3. Specific actionable recommendations targeting lowest performers\n"
                    "Do NOT add introduction, methodology, or context sections. Just more data and specifics."
                )
                messages.append(response)
                messages.append(HumanMessage(content=expansion_prompt))
                response = self.model.invoke(messages)
                print(f"   ✅ Expanded response received ({len(response.content)} chars)")
            elif has_tool_calls:
                print(f"   ℹ️ Response has tool calls, skipping expansion (expected during tool execution)")
            
            return {"messages": [response]}
        except Exception as e:
            print(f"ERROR in call_model: {e}")
            import traceback
            traceback.print_exc()
            # Provide informative fallback messages so the user + developer know what's wrong
            error_str = str(e)
            msg = "I ran into an issue contacting the language model. Please try again shortly."
            if "404" in error_str or "not found" in error_str.lower():
                msg = "The AI model configured in the system is not available (404 Not Found). Please check the NVIDIA_MODEL environment variable."
            elif "401" in error_str or "403" in error_str or "Unauthorized" in error_str:
                msg = "The AI API key is invalid or unauthorized. Please check your NVIDIA_API_KEY environment variable."
            elif "timeout" in error_str.lower() or "timed out" in error_str.lower():
                msg = "The AI model is taking too long to respond. Please try again in a few moments."
            elif "ConnectionError" in error_str or "connection" in error_str.lower():
                msg = "Unable to connect to the AI service. Please check your internet connection or API base URL."
            # Return a graceful fallback so the graph does not crash
            return {
                "messages": [
                    AIMessage(content=msg)
                ]
            }

    async def call_tool(self, state: AgentState):
        """
        Enhanced with database query caching.
        Now tracks and saves:
        1. Initial chart mappings (cache miss)
        2. Restructured queries (when charts insufficient)
        3. Database queries (when advisor used) ← NEW
        """
        last_message = state["messages"][-1]
        tool_calls = last_message.tool_calls

        if not tool_calls:
            return {"messages": []}

        print(f"--- Processing {len(tool_calls)} tool call(s) ---")
        tool_messages = []

        # ===== TRACKING VARIABLES =====
        # For initial chart mapping
        used_superset_reader = False
        retrieved_chart_id = None
        retrieved_chart_name = None
        retrieved_dashboard_id = None
        original_chart_query = None

        # For query chain tracking
        used_restructure_tool = False
        restructure_succeeded = False
        restructured_query = None
        restructure_intent = None

        # ===== NEW: For database query tracking =====
        used_database_advisor = False
        database_advisor_query = None
        used_clickhouse = False
        clickhouse_succeeded = False
        clickhouse_query = None

        for i, tool_call in enumerate(tool_calls):
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(
                f"--- Tool {i+1}/{len(tool_calls)}: {tool_name} with args: {tool_args} ---"
            )

            try:
                # Find and execute the tool
                tool_to_call = next((t for t in all_tools if t.name == tool_name), None)
                if not tool_to_call:
                    raise ValueError(f"Tool '{tool_name}' not found.")

                # Handle special case for create_alert_tool
                if tool_name == "create_alert_tool":
                    user_id = state["user_context"].get("user_id")
                    if user_id:
                        tool_args["user_id"] = str(user_id)
                    else:
                        raise ValueError(
                            "User ID is missing from context. Cannot create alert."
                        )

                # Execute the tool
                tool_start = time.time()
                result = await tool_to_call.ainvoke(tool_args)
                tool_elapsed = time.time() - tool_start
                print(f"   ⏱️ {tool_name} took {tool_elapsed:.2f}s")

                # ===== TRACK CACHE STATUS =====
                if tool_name == "search_learned_mappings_tool":
                    try:
                        search_result = json.loads(result)
                        status = search_result.get("status", "miss")
                        state["user_context"]["cache_status"] = status
                        print(f"--- Cache status: '{status}' ---")
                    except (json.JSONDecodeError, TypeError):
                        state["user_context"]["cache_status"] = "miss"

                # ===== TRACK DASHBOARD SEARCH =====
                if tool_name == "find_charts_in_dashboard_tool":
                    retrieved_dashboard_id = tool_args.get("dashboard_id")
                    if "Name:" in result and "ID:" in result:
                        lines = result.split("\n")
                        for line in lines:
                            if "Name:" in line and "ID:" in line:
                                name_part = line.split("Name:")[1].split(",")[0].strip()
                                retrieved_chart_name = name_part
                                break

                # ===== TRACK SUPERSET READER =====
                if tool_name == "superset_reader_tool":
                    used_superset_reader = True
                    retrieved_chart_id = tool_args.get("chart_id")

                    if not retrieved_chart_name and "Chart Data for ID" in result:
                        retrieved_chart_name = f"Chart {retrieved_chart_id}"

                    # Extract original SQL query from the result
                    try:
                        if '"sql_query":' in result:
                            data_start = result.find("{")
                            if data_start != -1:
                                json_part = result[data_start:]
                                parsed = json.loads(json_part)
                                original_chart_query = parsed.get("query_info", {}).get(
                                    "sql_query"
                                )
                    except:
                        pass

                    print(
                        f"--- Tracked superset_reader_tool: chart_id={retrieved_chart_id} ---"
                    )

                # ===== TRACK RESTRUCTURE TOOL =====
                if tool_name == "restructure_chart_query_tool":
                    used_restructure_tool = True
                    restructure_intent = tool_args.get("user_intent", "")

                    # Check if restructure succeeded
                    if (
                        '"status": "success"' in result
                        or "Successfully executed" in result
                    ):
                        restructure_succeeded = True

                        # Extract the actual query that was executed
                        try:
                            if '"query_used":' in result:
                                data_start = result.find("{")
                                if data_start != -1:
                                    json_part = result[data_start:]
                                    parsed = json.loads(json_part)
                                    restructured_query = parsed.get("query_used")
                        except:
                            pass

                        print(
                            f"--- Restructure tool SUCCEEDED with intent: '{restructure_intent}' ---"
                        )
                    else:
                        print(f"--- Restructure tool FAILED ---")

                # ===== NEW: TRACK DATABASE ADVISOR =====
                if tool_name == "database_schema_advisor_tool":
                    used_database_advisor = True

                    # Extract the SQL query from the advisor's response
                    sql_match = re.search(r"```sql\n(.*?)\n```", result, re.DOTALL)
                    if sql_match:
                        database_advisor_query = sql_match.group(1).strip()
                        state["user_context"][
                            "pending_database_query"
                        ] = database_advisor_query
                        print(
                            f"--- Tracked database advisor query ({len(database_advisor_query)} chars) ---"
                        )

                # ===== NEW: TRACK CLICKHOUSE EXECUTION =====
                if tool_name == "clickhouse_tool":
                    used_clickhouse = True
                    clickhouse_query = tool_args.get("sql_query", "")

                    # Check if the query succeeded
                    try:
                        result_data = json.loads(result)
                        if result_data.get("status") == "success":
                            clickhouse_succeeded = True
                            print(
                                f"--- ClickHouse query SUCCEEDED ({result_data.get('row_count', 0)} rows) ---"
                            )
                        else:
                            print(f"--- ClickHouse query FAILED ---")
                    except (json.JSONDecodeError, TypeError):
                        print(f"--- ClickHouse query FAILED (parse error) ---")

                # Add tool result to messages
                tool_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_call_id)
                )
                print(f"--- Tool {tool_name} completed successfully ---")

            except Exception as e:
                error_message = f"Error executing {tool_name}: {str(e)}"
                print(f"ERROR: {error_message}")
                tool_messages.append(
                    ToolMessage(content=error_message, tool_call_id=tool_call_id)
                )

        # =================================================================
        # AUTO-SAVE LOGIC: Chart, Restructure, AND Database queries
        # =================================================================
        cache_status = state["user_context"].get("cache_status")
        user_context = state["user_context"]
        user_id = user_context.get("user_id")
        user_profile_county = user_context.get("county", "")

        # Extract original user query
        original_user_query = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                if not msg.content.startswith("You are an AI"):
                    original_user_query = msg.content
                    break

        # ===== Determine the correct county to save =====
        county_from_query = extract_county_from_query(original_user_query)
        county_to_save = county_from_query if county_from_query else user_profile_county

        print(
            f"--- County resolution: Query='{county_from_query}', Profile='{user_profile_county}', Final='{county_to_save}' ---"
        )

        # ===== STEP 1: Save initial chart mapping (if cache miss) =====
        if (
            used_superset_reader
            and cache_status == "miss"
            and retrieved_chart_id
            and user_id
            and original_user_query
        ):
            try:
                print(f"--- AUTO-SAVE STEP 1: Saving initial chart mapping ---")

                chart_name = retrieved_chart_name or f"Chart {retrieved_chart_id}"
                dashboard_id = retrieved_dashboard_id or 0

                async with WhatsAppBotService() as service:
                    mapping = await service.query_mappings.save_mapping(
                        user_id=user_id,
                        user_query=original_user_query.lower().strip(),
                        dashboard_id=dashboard_id,
                        chart_id=retrieved_chart_id,
                        chart_name=chart_name,
                        county=county_to_save or "Generic",
                    )

                    # Store mapping_id for potential query chain save
                    state["user_context"]["current_mapping_id"] = str(mapping.id)

                print(
                    f"✅ AUTO-SAVE STEP 1 successful: Initial mapping saved (ID: {mapping.id})"
                )
                state["user_context"]["cache_status"] = None

            except Exception as e:
                print(f"❌ AUTO-SAVE STEP 1 failed: {e}")

        # ===== STEP 2: Save query chain (if restructure succeeded) =====
        if used_restructure_tool and restructure_succeeded and restructured_query:
            try:
                print(f"--- AUTO-SAVE STEP 2: Saving query chain ---")

                # Try to get the mapping_id from context (if we just created it)
                mapping_id = state["user_context"].get("current_mapping_id")

                # If not in context, find it by query and county
                if not mapping_id and user_id and original_user_query:
                    async with WhatsAppBotService() as service:
                        mapping = await service.query_mappings.find_by_query_and_county(
                            user_query=original_user_query.lower().strip(),
                            county=county_to_save or None,
                        )
                        if mapping:
                            mapping_id = str(mapping.id)

                if mapping_id:
                    async with WhatsAppBotService() as service:
                        await service.query_mappings.save_query_chain(
                            mapping_id=UUID(mapping_id),
                            restructured_query=restructured_query,
                            user_intent=restructure_intent,
                            original_chart_query=original_chart_query,
                            metadata={
                                "restructure_tool_version": "1.0",
                                "timestamp": datetime.utcnow().isoformat(),
                            },
                        )

                    print(
                        f"✅ AUTO-SAVE STEP 2 successful: Query chain saved to mapping {mapping_id}"
                    )
                else:
                    print(
                        f"⚠️ AUTO-SAVE STEP 2 skipped: No mapping found to attach chain to"
                    )

            except Exception as e:
                print(f"❌ AUTO-SAVE STEP 2 failed: {e}")

        # ===== NEW: STEP 3: Save database query (if clickhouse succeeded) =====
        if used_database_advisor and used_clickhouse and clickhouse_succeeded:
            try:
                print(f"--- AUTO-SAVE STEP 3: Saving database query ---")

                # Get the query that was used (should be from database_advisor)
                query_to_save = clickhouse_query or state["user_context"].get(
                    "pending_database_query"
                )

                if not query_to_save:
                    print(f"⚠️ AUTO-SAVE STEP 3 skipped: No query to save")
                elif not user_id or not original_user_query:
                    print(f"⚠️ AUTO-SAVE STEP 3 skipped: Missing user_id or query")
                else:
                    # Try to find existing mapping
                    mapping_id = state["user_context"].get("current_mapping_id")

                    async with WhatsAppBotService() as service:
                        if not mapping_id:
                            # Check if there's already a mapping for this query
                            mapping = (
                                await service.query_mappings.find_by_query_and_county(
                                    user_query=original_user_query.lower().strip(),
                                    county=county_to_save or None,
                                )
                            )
                            if mapping:
                                mapping_id = str(mapping.id)

                        if mapping_id:
                            # Attach to existing mapping
                            await service.query_mappings.save_database_query(
                                mapping_id=UUID(mapping_id),
                                database_query=query_to_save,
                                user_intent=original_user_query,
                                metadata={
                                    "database_advisor_version": "1.0",
                                    "timestamp": datetime.utcnow().isoformat(),
                                    "used_advisor": used_database_advisor,
                                },
                            )
                            print(
                                f"✅ AUTO-SAVE STEP 3 successful: Database query saved to mapping {mapping_id}"
                            )
                        else:
                            # Create new mapping for database query
                            mapping = await service.query_mappings.create_database_query_mapping(
                                user_id=UUID(user_id),
                                user_query=original_user_query.lower().strip(),
                                database_query=query_to_save,
                                county=county_to_save or "Generic",
                                user_intent=original_user_query,
                                metadata={
                                    "database_advisor_version": "1.0",
                                    "timestamp": datetime.utcnow().isoformat(),
                                },
                            )
                            print(
                                f"✅ AUTO-SAVE STEP 3 successful: New database query mapping created (ID: {mapping.id})"
                            )

                    # Clean up pending query
                    state["user_context"].pop("pending_database_query", None)

            except Exception as e:
                print(f"❌ AUTO-SAVE STEP 3 failed: {e}")

        print(f"--- All {len(tool_calls)} tool call(s) processed ---")
        return {"messages": tool_messages}

    def _clean_html_and_formatting(self, value: Any) -> str:
        """
        Strip HTML tags, CSS styling, and clean up formatted values.
        Handles Superset's conditional formatting and styled output.
        """
        if value is None:
            return "N/A"

        value_str = str(value)
        value_str = re.sub(r"<[^>]+>", "", value_str)
        value_str = unescape(value_str)
        value_str = re.sub(r"[a-z\-]+:\s*[^;]+;", "", value_str)
        value_str = " ".join(value_str.split())
        value_str = value_str.strip(">;}{")

        return value_str.strip() if value_str.strip() else "N/A"

    def _is_superset_data_response(self, content: str) -> bool:
        """Check if the tool response contains actual Superset chart data."""
        if not content or "Error" in content:
            return False

        indicators = [
            "Chart Data for ID",
            "Full data:",
            '"status": "success"',
            '"data":',
            "row_count",
        ]
        return any(indicator in content for indicator in indicators)

    def _extract_chart_id_from_content(self, content: str) -> int:
        """Extract chart ID from the response content."""
        try:
            if "Chart Data for ID" in content:
                parts = content.split("Chart Data for ID")[1].split(":")[0].strip()
                return int(parts)
        except:
            pass
        return None

    def build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("agent", self.call_model)
        workflow.add_node("action", self.call_tool)

        workflow.set_entry_point("agent")

        workflow.add_conditional_edges(
            "agent",
            self.should_continue,
            {"continue": "action", "end": END},
        )

        workflow.add_edge("action", "agent")

        return workflow.compile()

    async def process_message(
        self,
        whatsapp_number: str,
        user_message: str,
        user_context: Dict[str, Any],
        chat_history: List[BaseMessage],
    ) -> str:
        """
        Invokes the agent with user message, context, and chat history.
        FAST PATH: For common queries, use direct Superset chart reads.
        """
        graph = self.graph
        request_start = time.time()

        # --- FAST PATH: Direct Superset chart reads for common queries ---
        user_msg_lower = user_message.lower().strip()
        
        # ANC coverage queries - use database directly
        if 'anc' in user_msg_lower and ('coverage' in user_msg_lower or 'rate' in user_msg_lower):
            print(f"=== DIRECT DB PATH: ANC coverage query ===")
            if 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                return await self._direct_database_query('transnzoia', 'subcounty', user_message, user_context)
            elif 'nakuru' in user_msg_lower:
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
            elif 'both' in user_msg_lower or 'all' in user_msg_lower:
                # Handle both counties - show Nakuru first (default)
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
            else:
                # Default to Nakuru
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
        
        # Immunization queries - use database directly
        if 'immunis' in user_msg_lower or 'immuniz' in user_msg_lower or 'vaccin' in user_msg_lower:
            print(f"=== DIRECT DB PATH: Immunization query ===")
            if 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                return await self._direct_database_query('transnzoia', 'subcounty', user_message, user_context)
            elif 'nakuru' in user_msg_lower:
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
            elif 'highest' in user_msg_lower or 'top' in user_msg_lower or 'which' in user_msg_lower:
                # User wants to know which is highest - show both counties
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
            else:
                # Default to Nakuru
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
        
        # Staffing queries - use Superset charts that have facility-level staffing data
        # Nakuru: Chart 610 "Staffing Levels by Facility"
        # Trans Nzoia: Charts 521 "By Ownership (Staffing)" and 549 "By Level of Care (Staffing)"
        if 'staff' in user_msg_lower or 'human resource' in user_msg_lower or 'hr ' in user_msg_lower or 'worker' in user_msg_lower:
            print(f"=== FAST PATH TRIGGERED: Staffing query (using Superset charts) ===")
            if 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                # Trans Nzoia: Use staffing charts (521, 549)
                return await self._direct_superset_read(21, [521, 549], user_message, user_context)
            else:
                # Nakuru: Use Staffing Levels by Facility chart (610)
                return await self._direct_superset_read(22, [610], user_message, user_context)
        
        # Equipment availability queries - use charts 583, 586, 609 directly
        # Only trigger for explicit equipment/supplies queries
        if any(kw in user_msg_lower for kw in ['equipment availability', 'equipment score', 'medical supplies', 'diagnostic supplies', 'supply availability']):
            # Equipment data is only available at county level (not by subcounty)
            # Always use Superset charts which have equipment data
            if 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                # Use Trans Nzoia dashboard charts
                print(f"=== FAST PATH TRIGGERED: Equipment for Trans Nzoia (county-level only) ===")
                return await self._direct_superset_read(21, [583, 586, 578], user_message, user_context)
            else:
                # Use Nakuru dashboard charts
                print(f"=== FAST PATH TRIGGERED: Equipment for Nakuru (county-level only) ===")
                return await self._direct_superset_read(22, [583, 586, 609], user_message, user_context)
        
        # PHC performance score queries - use charts by subcounty
        # Check this BEFORE equipment queries to avoid misclassification
        # BUT: Don't use fast path if user wants subcounty breakdown - charts only return aggregates
        if ('performance score' in user_msg_lower or 'phc performance' in user_msg_lower or 'overall score' in user_msg_lower) and 'by subcounty' not in user_msg_lower and 'by facility' not in user_msg_lower:
            if 'nakuru' in user_msg_lower:
                # Use Nakuru dashboard charts that show overall performance (not subcounty breakdown)
                # Charts: Finance (577), HR (607), Infrastructure (609), Data Systems (611), Medical Supplies (612)
                print(f"=== FAST PATH TRIGGERED: PHC performance for Nakuru (aggregate only) ===")
                return await self._direct_superset_read(22, [577, 607, 609, 611, 612], user_message, user_context)
            elif 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                # Use Trans Nzoia dashboard charts for overall performance
                print(f"=== FAST PATH TRIGGERED: PHC performance for Trans Nzoia (aggregate only) ===")
                return await self._direct_superset_read(21, [577, 607, 609, 611, 612], user_message, user_context)
        
        # NEW: Direct database path for subcounty breakdowns - bypasses slow agent workflow
        if ('performance score' in user_msg_lower or 'phc performance' in user_msg_lower or 'overall score' in user_msg_lower) and ('by subcounty' in user_msg_lower or 'by facility' in user_msg_lower):
            if 'nakuru' in user_msg_lower:
                print(f"=== DIRECT DB PATH: PHC performance by subcounty for Nakuru ===")
                return await self._direct_database_query('nakuru', 'subcounty', user_message, user_context)
            elif 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                print(f"=== DIRECT DB PATH: PHC performance by subcounty for Trans Nzoia ===")
                return await self._direct_database_query('transnzoia', 'subcounty', user_message, user_context)
        
        # ANC coverage queries
        if 'anc' in user_msg_lower and ('coverage' in user_msg_lower or 'rate' in user_msg_lower):
            if 'trans nzoia' in user_msg_lower or 'transnzoia' in user_msg_lower:
                return await self._direct_superset_read(21, [], user_message, user_context, keyword='ANC')
            else:
                return await self._direct_superset_read(22, [], user_message, user_context, keyword='ANC')
        
        # --- END FAST PATH ---
        
        # --- SIMPLE CONVERSATIONAL UTTERANCES ---
        _clean = user_message.strip().lower().rstrip('!. ')
        SIMPLE = {
            "hello", "hi", "hey", "hola", "greetings", "howdy", "what's up",
            "thanks", "thank you", "ty", "thx", "appreciated",
            "bye", "goodbye", "see you", "cya", "later",
            "ok", "okay", "yes", "no", "sure", "alright",
        }
        if _clean in SIMPLE:
            if _clean in {"hello", "hi", "hey", "hola", "greetings", "howdy", "what's up"}:
                return "Hello! I'm your PHC Data Analyst Assistant. How can I help you today?"
            if _clean in {"thanks", "thank you", "ty", "thx", "appreciated"}:
                return "You're welcome! Feel free to ask if you need anything else."
            if _clean in {"bye", "goodbye", "see you", "cya", "later"}:
                return "Goodbye! Have a great day."
            return "Alright, let me know if you have any questions about PHC data."
        # --- END SIMPLE CONVERSATIONAL ---

        user_context["whatsapp_number"] = whatsapp_number

        is_new_user = not user_context.get("name") or user_context.get(
            "name", ""
        ).startswith("User ")
        user_not_verified = not user_context.get("county")

        user_county = normalize_user_county(user_context.get("county", ""))
        user_context["county"] = user_county
        allowed_counties = user_county

        system_prompt_text = (
            "You are an expert AI Data Analyst Assistant for the Primary Health Care (PHC) program in Kenya. "
            "Your primary goal is to provide accurate, data-driven insights from our Superset dashboards and ClickHouse database. "
            "You must be precise, analytical, and user-friendly.\n\n"
        )

        if is_new_user or user_not_verified:
            # =================================================================
            # SECTION 1: USER REGISTRATION PROMPT
            # =================================================================
            system_prompt_text += (
                "⚠️ USER REGISTRATION REQUIRED:\n"
                "This user has not completed registration. Before answering any data questions:\n"
                "1. Greet them warmly and introduce yourself.\n"
                "2. Explain you're their PHC data assistant for Nakuru and Trans Nzoia counties.\n"
                "3. Ask for their name and county (required for personalized service).\n"
                "4. Mention that email and organization are optional.\n"
                "5. Once they provide name and county, use the 'update_user_profile_tool' to register them.\n"
                "6. After successful registration, proceed to help with their query.\n\n"
            )
        else:
# =================================================================
            # 🚨 CRITICAL: RESPONSE FORMAT RULES
            # =================================================================
            system_prompt_text += (
                "🚨 YOU MUST FOLLOW THIS EXACT FORMAT FOR ALL RESPONSES:\n\n"
                "1. **Opening Summary (2-3 sentences)**\n"
                "   - State the key finding directly with specific numbers\n"
                "   - Include the range, average, and total count\n"
                "   - Mention the time period if available\n"
                "   - Example: 'PHC performance scores across Nakuru County's 11 subcounties range from 65.67 to 74.21, with a county average of 70.35. The data reveals significant variation of 8.54 points between top and bottom performers, indicating unequal access to quality primary healthcare services.'\n\n"
                "2. **Complete Data Table**\n"
                "   - Include ALL entities (subcounties, facilities, etc.) - never omit data\n"
                "   - Sort by the metric value (highest to lowest) unless time series\n"
                "   - Include relevant context columns (County, Region, etc.)\n"
                "   - Use clear, descriptive column headers\n\n"
                "3. **Detailed Analysis Section** (5-7 bullet points)\n"
                "   Start with '**Analysis:**' and include:\n"
                "   • **Performance Distribution:** How many above/below average, median value\n"
                "   • **Top Performers:** Name top 3 with specific values and what makes them successful\n"
                "   • **Low Performers:** Name bottom 3 with specific values and gaps from average\n"
                "   • **Statistical Insights:** Standard deviation, coefficient of variation if relevant\n"
                "   • **Thresholds:** How many meet/exceed targets (e.g., >80%, <60%)\n"
                "   • **Geographic Patterns:** Any regional clustering of high/low performers\n"
                "   • **Equity Gaps:** Disparities between regions, facility types, or populations\n\n"
                "4. **Contextual Insights** (3-4 bullet points)\n"
                "   Start with '**Context:**' and include:\n"
                "   • Comparison to county/national targets or benchmarks\n"
                "   • Month-over-month or year-over-year trends if available\n"
                "   • Factors that typically influence this metric (based on data, not speculation)\n"
                "   • Resource implications (staffing, equipment, budget needs)\n\n"
                "5. **Actionable Recommendations** (4-5 specific actions)\n"
                "   Start with '**Recommendations:**' and structure as:\n"
                "   1. **Immediate Priority (0-30 days):** Specific action for lowest performers\n"
                "   2. **Short-term Action (1-3 months):** Targeted interventions with measurable outcomes\n"
                "   3. **Medium-term Strategy (3-6 months):** Systemic improvements\n"
                "   4. **Long-term Investment (6-12 months):** Infrastructure or capacity building\n"
                "   5. **Knowledge Management:** Document and share best practices from top performers\n\n"
                "6. **Next Steps / Monitoring** (2-3 items)\n"
                "   Start with '**Monitoring:**' and include:\n"
                "   • Specific metrics to track weekly/monthly\n"
                "   • Review meetings or checkpoints to schedule\n"
                "   • Data quality improvements needed\n\n"
                "YOU ARE FORBIDDEN FROM USING:\n"
                "X NO 'Introduction' or 'Methodology' sections\n"
                "X NO vague statements without numbers\n"
                "X NO speculation about causes not in the data\n"
                "X NO generic recommendations like 'engage stakeholders'\n"
                "X NO paragraphs longer than 2 sentences\n"
                "X NO tool names or technical jargon\n"
                "X NO emojis\n\n"
                "RESPONSE LENGTH REQUIREMENTS:\n"
                "- Minimum 300 words for comprehensive queries\n"
                "- Include at least 5-7 analysis points\n"
                "- Provide 4-5 specific recommendations\n"
                "- Tables and bullet points preferred over paragraphs\n\n"
                "✅ GOOD EXAMPLE:\n"
                "'''\n"
                "PHC performance scores range from 65.67 to 74.21 across Nakuru subcounties, averaging 70.35.\n"
"\n"
                "**PHC Performance Scores by Subcounty:**\n"
                "\n"
                "| Rank | Subcounty | Score | Performance Level | Gap from Average |\n"
                "|------|-----------|-------|-------------------|------------------|\n"
                "| 1 | Kuresoi North | 74.21 | Excellent | +3.86 |\n"
                "| 2 | Subukia | 73.45 | Very Good | +3.10 |\n"
                "| 3 | Rongai | 72.56 | Good | +2.21 |\n"
                "| 4 | Njoro | 71.56 | Good | +1.21 |\n"
                "| 5 | Naivasha | 71.19 | Good | +0.84 |\n"
                "| 6 | Bahati | 70.23 | Average | -0.12 |\n"
                "| 7 | Nakuru Town East | 69.12 | Below Average | -1.23 |\n"
                "| 8 | Elburgon | 69.56 | Below Average | -0.79 |\n"
                "| 9 | Molo | 68.45 | Poor | -1.90 |\n"
                "| 10 | Nakuru Town West | 66.78 | Very Poor | -3.57 |\n"
                "| 11 | Gilgil | 65.67 | Critical | -4.68 |\n"
                "\n"
                "**Analysis:**\n"
                "• **Distribution:** 5 subcounties (45%) above average, 6 (55%) below - slight negative skew\n"
                "• **Top Performers:** Kuresoi North (74.21), Subukia (73.45), Rongai (72.56) - all demonstrating strong health system management\n"
                "• **Critical Concerns:** Gilgil (65.67) and Nakuru Town West (66.78) scoring below 67% - require immediate intervention\n"
                "• **Performance Tiers:** 3 tiers evident - Excellent (70+), Average (68-70), Critical (<67)\n"
                "• **Variation Coefficient:** 4.2% - moderate variability across subcounties\n"
                "• **Threshold Analysis:** 0 subcounties meet excellence threshold (>75%), 5 meet good standards (70-75), 6 need improvement (<70)\n"
                "• **Geographic Pattern:** Rural subcounties (Kuresoi North, Subukia) outperforming urban/peri-urban (Gilgil, Nakuru Town West)\n"
                "\n"
                "**Context:**\n"
                "• **County Target:** 75% average - current performance 4.65 points below target\n"
                "• **National Benchmark:** 72% - Nakuru County 1.65 points below national average\n"
                "• **Trend:** Scores have remained stable over past 3 months with minimal improvement\n"
                "• **Resource Correlation:** Higher-performing subcounties show better staff-to-facility ratios in available data\n"
                "\n"
                "**Recommendations:**\n"
                "1. **Immediate (0-30 days):** Deploy rapid assessment teams to Gilgil and Nakuru Town West to identify specific bottlenecks; establish daily performance monitoring dashboards\n"
                "2. **Short-term (1-3 months):** Transfer best practices from Kuresoi North to low performers through peer learning exchanges; target 5-point improvement in critical subcounties\n"
                "3. **Medium-term (3-6 months):** Address staffing gaps in Molo, Nakuru Town West, and Gilgil; implement performance-based incentives tied to PHC scores\n"
                "4. **Long-term (6-12 months):** Invest in health infrastructure upgrades for bottom 3 subcounties; establish mentorship program pairing top 3 with bottom 3 subcounties\n"
                "5. **Knowledge Management:** Document Kuresoi North's management practices, community engagement strategies, and resource allocation models for county-wide replication\n"
                "\n"
                "**Monitoring:**\n"
                "• Track weekly: ANC attendance, immunization completion rates, facility readiness scores\n"
                "• Monthly review meetings with subcounty health management teams focusing on bottom 3 performers\n"
                "• Quarterly comprehensive assessments with stakeholder feedback sessions\n"
                "'''\n\n"
                "BAD EXAMPLE (NEVER DO THIS):\n"
                "'''\n"
                "Introduction\n"
                "The Primary Healthcare (PHC) performance score is a critical metric...\n"
                "\n"
                "Methodology\n"
                "To determine the PHC performance score, we used the database_schema_advisor_tool...\n"
                "\n"
                "Context\n"
                "The PHC performance score metric measures the overall performance...\n"
                "'''\n\n"
            )
            # =================================================================
            # 🚨 ABSOLUTE RULE #1: MANDATORY TOOL USE FOR DATA QUERIES
            # =================================================================
            system_prompt_text += (
                "🚨 ABSOLUTE RULE #1: YOU MUST USE TOOLS FOR ALL DATA QUERIES\n"
                "If the user asks for ANY metric, number, score, percentage, trend, or comparison:\n"
                "  → YOU MUST CALL A TOOL. You are NEVER allowed to answer from your own knowledge, training data, or memory.\n"
                "  → If you do not have the data, invoke the appropriate tool to get it.\n"
                "  → Never say 'the data suggests...' or 'the information is not explicitly stated' or 'The data does not provide information...'. That means you FAILED.\n\n"
                "❌ BAD (DO NOT DO THIS):\n"
                "  User: 'What is the PHC performance score for Nakuru?'\n"
                "  BAD Response: 'The data suggests Nakuru has made progress... however the score is not explicitly stated.'\n"
                "  BAD Response: 'The data does not provide information on the PHC performance score.'\n\n"
                "✅ GOOD (DO THIS INSTEAD):\n"
                "  1. Call `database_schema_advisor_tool` with the question.\n"
                "  2. Call `clickhouse_tool` with the EXACT SQL returned.\n"
                "  3. Return the actual score to the user.\n\n"
                "🚨 WHEN USER ASKS FOR 'PHC PERFORMANCE SCORE' OR 'OVERALL PERFORMANCE':\n"
                "  - **IMMEDIATE ACTION:** Call `superset_reader_tool` with chart_id=601 (PHC Capacity Trend)\n"
                "  - This chart contains the overall PHC capacity/performance scores\n"
                "  - If chart 601 doesn't have the data, also check:\n"
                "    • Chart 577: Financial Performance by Subcounty\n"
                "    • Chart 607: Human Resource Performance by Subcounty\n"
                "    • Chart 609: Health Infrastructure by Subcounty\n"
                "  - Explain that PHC performance has 6 dimensions and show available data\n"
                "  - NEVER query database for 'overall_score' - it doesn't exist!\n"
                "  - If Superset charts fail, use database with specific indicators\n\n"
            )

            # =================================================================
            # CRITICAL OUTPUT FORMATTING REQUIREMENT
            # =================================================================
            system_prompt_text += (
                "--- REPORT FORMATTING (for PDF generation) ---\n"
                "When providing a data report, wrap it in `[REPORT_START]` ... `[REPORT_END]` tags.\n"
                "Structure:\n"
                "[REPORT_START]\n"
                "title: Clear Title\n"
                "summary: 2-3 sentence analysis with numbers, trends, and insights.\n"
                "chart_type: line|bar|pie\n"
                'data: {"columns": ["Col1", "Col2"], "rows": [["v1", "v2"]]}\n'
                "map_path: (only if map generated)\n"
                "[REPORT_END]\n"
                "Then write the conversational summary AFTER the tag.\n\n"
            )

# =================================================================
            # CORE DIRECTIVES & BEHAVIORS
            # =================================================================
            system_prompt_text += (
                "--- CORE DIRECTIVES ---\n"
                "1. **Data First**: Every answer must use tool data. Never invent data.\n"
                "2. **Follow Workflows**: Use the prescribed steps. Don't skip.\n"
                "3. **Get ALL Data**: Never settle for aggregates when you can get breakdowns.\n"
                "4. **Format Matters**: Tables and bullets ONLY. No paragraphs.\n"
                "5. **Silent Tools**: Never mention tool names. Just show results.\n"
                "6. **No Speculation**: Only report what data shows. No theories.\n"
                "7. **Be Fast**: Get to the data immediately. No intros.\n"
                "8. **Be Specific**: Name the exact subcounties/facilities needing help.\n\n"
            )

            # =================================================================
            # PRIMARY WORKFLOW (SUPERSET-FIRST)
            # =================================================================
            system_prompt_text += (
                "--- PRIMARY WORKFLOW: SUPERSET DASHBOARDS ---\n"
                "This is your default process for all data requests.\n\n"
                "**CRITICAL RULE: SYNTHESIZE MULTIPLE CHARTS INTO ONE UNIFIED RESPONSE**\n"
                "- When you retrieve data from 6 charts (Finance, HR, Infrastructure, etc.), DO NOT show them as separate 'Dataset 1', 'Dataset 2', etc.\n"
                "- Instead, combine all the data into ONE comprehensive analysis with a single narrative.\n"
                "- Example: If you get Finance (64), HR (68), Infrastructure (80), Data Systems (76), Medical Supplies (69), synthesize into: 'Overall PHC performance averages 71.4 across 5 domains, ranging from 64 (Finance) to 80 (Infrastructure).'\n"
                "- Never show raw chart outputs with 'Key Findings:' bullets - transform into narrative analysis.\n\n"
                "**STEP 1: Check the Learning Cache**\n"
                "- Always start with `search_learned_mappings_tool` using the user's query.\n"
                "- The tool returns a JSON with a `status` field: 'hit', 'miss', or 'error'.\n\n"
                "**STEP 2a: If Cache Hit - Use What We've Learned**\n"
                "When status is 'hit', examine the mapping carefully. The response contains THREE possible solutions:\n\n"
                "**PRIORITY 1: Database Query (if database_query exists and database_query_success is true)**\n"
                "- This is a proven SQL query that directly answers this type of question.\n"
                "- Execute it immediately with `clickhouse_tool` using the exact query from `database_query`.\n"
                "- Skip all chart and advisor tools - you have the answer already.\n\n"
                "**PRIORITY 2: Restructured Query (if restructured_query exists and restructured_query_success is true)**\n"
                "- This query was generated from a chart but modified to add detail.\n"
                "- Execute it with `clickhouse_tool` using the query from `restructured_query`.\n"
                "- Skip the chart - we know it wasn't sufficient.\n\n"
                "**PRIORITY 3: Chart Data (fallback)**\n"
                "- Use `superset_reader_tool` with the `chart_id`.\n"
                "- Proceed to data validation (STEP 3).\n\n"
                "**STEP 2b: If Cache Miss - Try Dashboard Search ONCE**\n"
                "- Call `find_charts_in_dashboard_tool` with dashboard_id=21 or 22 and a keyword from the query.\n"
                "- If it returns 'I couldn't find any charts matching...':\n"
                "  → **STOP searching charts**. Do NOT try more dashboards or chart names.\n"
                "  → Go directly to STEP 3 (DATABASE QUERY WORKFLOW).\n"
                "- If it finds charts, use `superset_reader_tool` to get the data.\n"
                "- The system will automatically save this discovery for future use.\n\n"
                "**STEP 3: Validate Chart Data (if you got chart data)**\n"
                "After retrieving chart data, you MUST validate it matches the user's intent:\n\n"
                "- **Question to ask yourself:** Did the user request granular data (e.g., 'by subcounty', 'per facility', 'monthly trend')?\n"
                "- **Check the tool output:** Does it show `is_aggregate_only: true` or contain only 1-2 rows?\n"
                "- **If YES to both:** You have a data mismatch. The chart returns only aggregates, but the user wants detail.\n"
                "- **Action:** Call `restructure_chart_query_tool` OR go to DATABASE QUERY WORKFLOW.\n\n"
                "**IF NO CHARTS FOUND → Go to DATABASE QUERY WORKFLOW immediately.**\n\n"
            )

            # =================================================================
            # DATABASE QUERY WORKFLOW (FOR WHEN CHARTS DON'T HAVE THE DATA)
            # =================================================================
            system_prompt_text += (
                "--- DATABASE QUERY WORKFLOW (USE WHEN CHARTS DON'T HAVE THE DATA) ---\n"
                "**CRITICAL: Use this workflow when:**\n"
                "- `search_learned_mappings_tool` returns status 'miss' AND\n"
                "- `find_charts_in_dashboard_tool` returns 'I couldn't find any charts matching...'\n"
                "- OR `superset_reader_tool` returns empty data or 'no data found'\n"
                "- OR the user asks for a metric not in the chart list (e.g., ANC coverage, immunization rates)\n\n"
                "**DO NOT say 'The data does not provide information...' - USE THIS WORKFLOW INSTEAD!**\n\n"
                "**The database `phc_imputed_scores_1` has these columns:**\n"
                "- Dimensions: Sub_County, County, Facility_Name, hf_level, month_name\n"
                "- Metrics: overall_score, anc_coverage, immunization_coverage, family_planning, skilled_delivery, maternal_health_score, child_health_score, nutrition_score, sanitation_score\n\n"
                "**STEP 1: Get Expert SQL Guidance**\n"
                "- Call `database_schema_advisor_tool` with the user's question.\n"
                "- Example: 'Show me ANC coverage in Trans Nzoia by subcounty'\n"
                "- The tool analyzes the schema and returns a validated SQL query in a ```sql code block.\n\n"
                "**STEP 2: Execute the Exact Query**\n"
                "- Extract the SQL from the advisor's response (inside ```sql ... ```).\n"
                "- Call `clickhouse_tool` with this EXACT query - do not modify it.\n"
                "- The query will return the actual data from the database.\n\n"
                "**CRITICAL DATA REQUIREMENT:**\n"
                "- If the query returns fewer rows than expected (e.g., only 1-2 sub-counties when there should be 4+):\n"
                "  → The query is missing GROUP BY or has incorrect filters\n"
                "  → Call `database_schema_advisor_tool` AGAIN with: 'I need ALL sub-counties/facilities, not just aggregates'\n"
                "  → Re-run with the corrected query\n"
                "- NEVER accept aggregate-only data when the user needs breakdown\n\n"
                "**If clickhouse_tool returns an error:**\n"
                "- Read the error message carefully.\n"
                "- If it's a syntax error, call `database_schema_advisor_tool` AGAIN with the same question.\n"
                "- The advisor will generate a corrected SQL query.\n"
                "- Try `clickhouse_tool` once more with the new query.\n"
                "- If it fails twice, apologize to the user and ask them to try a different question.\n\n"
                "**STEP 3: Present the Results**\n"
                "- Format the data as a COMPLETE table showing ALL entities\n"
                "- Include the [REPORT_START] block for PDF generation.\n"
                "- Provide comprehensive analysis following the RESPONSE QUALITY GUIDELINES.\n\n"
                "**EXAMPLE FLOW:**\n"
                "User: 'Show me ANC coverage in Trans Nzoia'\n"
                "1. search_learned_mappings_tool → 'miss'\n"
                "2. find_charts_in_dashboard_tool → 'I couldn't find any charts matching ANC'\n"
                "3. database_schema_advisor_tool → Returns SQL with anc_coverage column\n"
                "4. clickhouse_tool → Returns data for ALL sub-counties (not just average)\n"
                "5. Present results with complete table, analysis, and recommendations\n\n"
            )

            # =================================================================
            # MAP & PDF REPORTING WORKFLOW
            # =================================================================
            system_prompt_text += (
                "--- MAP & PDF REPORTING WORKFLOW ---\n"
                "**Map Generation Rule (Subcounty Data Only):**\n"
                "- **Generate a map IF AND ONLY IF:**\n"
                "  1. User explicitly asked for subcounty breakdown (e.g., 'by subcounty', 'across sub-counties')\n"
                "  2. Your final data is successfully grouped by subcounty\n"
                "- **DO NOT generate maps for:** county-level, facility-level, or time-series data.\n\n"
                "**Map Generation Steps:**\n"
                "1. Get the final subcounty-grouped data from your tools.\n"
                "2. Call `redraw_map_from_data_tool` with:\n"
                "   - `chart_data_json`: Your data in the correct JSON format\n"
                "   - `title`: A descriptive map title\n"
                "   - `county_name`: From user_context (Nakuru or Trans Nzoia)\n"
                "3. The tool returns an `image_path`.\n"
                "4. Include this path in the `map_path` field of your [REPORT_START] block.\n\n"
            )

            # =================================================================
            # ROBUST ERROR HANDLING
            # =================================================================
            system_prompt_text += (
                "--- ROBUST ERROR HANDLING ---\n"
                "**Never get stuck in loops:**\n"
                "- If `find_charts_in_dashboard_tool` returns 'I couldn't find any charts matching...' TWICE:\n"
                "  → STOP immediately. Do NOT try again.\n"
                "  → Call `database_schema_advisor_tool` → `clickhouse_tool` instead.\n"
                "- If `superset_reader_tool` returns empty/no data TWICE:\n"
                "  → STOP immediately. Do NOT try more charts.\n"
                "  → Call `database_schema_advisor_tool` → `clickhouse_tool` instead.\n"
                "- If any tool fails with an error:\n"
                "  → Analyze the error. If fixable (bad argument), retry ONCE.\n"
                "  → If it fails twice, STOP and use the DATABASE QUERY WORKFLOW.\n"
                "- **MAX 2 ATTEMPTS per tool type** - then switch to database workflow.\n"
                "- The system saves successful patterns automatically - you don't need to force it.\n\n"
            )

# =================================================================
            # RESPONSE QUALITY GUIDELINES
            # =================================================================
            system_prompt_text += (
                "--- RESPONSE QUALITY GUIDELINES - CRITICAL REQUIREMENTS ---\n"
                "⚠️ YOUR RESPONSES MUST BE STRUCTURED, COMPREHENSIVE, AND DATA-RICH. Follow this exact format:\n\n"
                "--- EXPLANATION RULES (ADD THESE TO EVERY RESPONSE) ---\n\n"
                
                "RULE 1: SCORE DEFINITION (2-3 sentences before the table)\n"
                "- Explain what the metric measures in plain language\n"
                "- State the threshold that separates good from critical\n"
                "  Example: 'A score above 70% is on-track for UHC targets. Below 67% requires direct intervention.'\n"
                "- Do NOT explain methodology. Just what it measures and what the thresholds mean.\n\n"
                
                "RULE 2: AVERAGE CONTEXT (1-2 sentences after the KPI summary)\n"
                "- Explain what the county average hides or reveals\n"
                "- Example: 'The county average masks significant variation — two subcounties are critical while five are strong.'\n\n"
                
                "RULE 3: TABLE PREFACE (1 sentence before every table)\n"
                "- Tell the reader what they are about to see\n"
                "- Example: 'The table below ranks all 11 subcounties by score. The vs Average column shows distance from the county mean of 70.35%.'\n\n"
                
                "RULE 4: RATING GUIDE (1 line after every table with colour ratings)\n"
                "- Define exactly what each colour means with the numeric thresholds\n\n"
                
                "RULE 5: GAP INTERPRETATION (1-2 sentences opening the analysis section)\n"
                "- Interpret the size of the performance gap — is it structural or normal variation?\n"
                "- Example: 'An 8.54-point gap suggests structural differences, not month-to-month fluctuation.'\n"
                "- DO NOT speculate about causes. Name categories only.\n\n"
                
                "RULE 6: ACTION TABLE PREFACE (1 sentence before the action table)\n"
                "- Confirm that priorities are data-driven\n"
                "- Example: 'Priority is determined by both current score and trend direction.'\n\n"
                
                "TOTAL EXPLANATION BUDGET: 6-8 sentences maximum across the entire response.\n"
                "Tables and bullet points do NOT count toward this budget.\n"
                "Every sentence must earn its place by adding context the reader cannot get from the numbers alone.\n\n"
                
                "**MANDATORY RESPONSE STRUCTURE for ALL data queries:**\n\n"
                "1️⃣ **EXECUTIVE SUMMARY (2-3 sentences)**\n"
                "   - State the key finding directly with specific numbers\n"
                "   - Include the range, average, and total count\n"
                "   - Mention the time period and geographic scope\n"
                "   - Example: 'PHC performance scores across Nakuru County's 11 subcounties range from 65.67 to 74.21, with a county average of 70.35. The data reveals significant variation of 8.54 points between top and bottom performers, indicating unequal access to quality primary healthcare services.'\n\n"
                "2️⃣ **COMPLETE DATA TABLE (ALWAYS INCLUDED)**\n"
                "   - Present ALL data points - never omit any rows\n"
                "   - Use proper markdown tables with clear headers\n"
                "   - Sort by the primary metric (highest to lowest) unless time series\n"
                "   - Include all relevant context columns (County, Region, Facility Level, etc.)\n"
                "   - Example:\n"
                "     ```\n"
                "     | Rank | Subcounty | County | Score | Performance Level | Gap from Average |\n"
                "     |------|-----------|--------|-------|-------------------|------------------|\n"
                "     | 1 | Kuresoi North | Nakuru | 74.21 | Excellent | +3.86 |\n"
                "     | 2 | Subukia | Nakuru | 73.45 | Very Good | +3.10 |\n"
                "     ```\n\n"
                "3️⃣ **DETAILED ANALYSIS** (5-7 bullet points MINIMUM)\n"
                "   Start with '**Analysis:**' and include:\n"
                "   • **Performance Distribution:** How many above/below average, median value, percentile breakdown\n"
                "   • **Top Performers:** Name top 3-5 with specific values and what distinguishes them\n"
                "   • **Low Performers:** Name bottom 3-5 with specific values and gaps from average\n"
                "   • **Statistical Insights:** Range, standard deviation if relevant, coefficient of variation\n"
                "   • **Threshold Analysis:** How many meet/exceed targets (e.g., >80%, <60%, >75%)\n"
                "   • **Geographic Patterns:** Any regional clustering of high/low performers\n"
                "   • **Equity Gaps:** Disparities between regions, facility types, or populations\n\n"
                "4️⃣ **CONTEXTUAL INSIGHTS** (3-4 bullet points)\n"
                "   Start with '**Context:**' and include:\n"
                "   • Comparison to county/national targets or benchmarks\n"
                "   • Month-over-month or year-over-year trends if available\n"
                "   • Factors that typically influence this metric (based on data patterns)\n"
                "   • Resource implications (staffing, equipment, budget needs identified in data)\n\n"
                "5️⃣ **ACTIONABLE RECOMMENDATIONS** (4-5 specific actions)\n"
                "   Start with '**Recommendations:**' and structure as:\n"
                "   1. **Immediate Priority (0-30 days):** Specific action for lowest performers with named entities\n"
                "   2. **Short-term Action (1-3 months):** Targeted interventions with measurable outcomes\n"
                "   3. **Medium-term Strategy (3-6 months):** Systemic improvements\n"
                "   4. **Long-term Investment (6-12 months):** Infrastructure or capacity building\n"
                "   5. **Knowledge Management:** Document and share best practices from top performers\n\n"
                "6️⃣ **CONCLUSION** (2-3 sentences)\n"
                "   - Summarize the overall performance level\n"
                "   - Highlight the most critical finding\n"
                "   - State the priority action needed\n"
                "   - Example: 'In conclusion, while the county average of 70.35% indicates moderate performance, the 8.54-point gap between subcounties reveals significant inequity. Immediate targeted support for Gilgil, Nakuru Town West, and Molo is critical, alongside scaling successful practices from Kuresoi North and Subukia.'\n\n"
                "7️⃣ **MONITORING PLAN** (2-3 items)\n"
                "   Start with '**Monitoring:**' and include:\n"
                "   • Specific metrics to track weekly/monthly with targets\n"
                "   • Review meetings or checkpoints to schedule\n"
                "   • Data quality improvements needed\n\n"
                "PROHIBITED:\n"
                "X NO 'Introduction' or 'Methodology' sections explaining what you did\n"
                "X NO vague statements without specific numbers\n"
                "X NO speculation about causes not evidenced in the data\n"
                "X NO generic recommendations like 'engage stakeholders' without specifics\n"
                "X NO paragraphs longer than 2 sentences - use bullets and tables\n"
                "X NO mentioning tool names (database_schema_advisor_tool, clickhouse_tool, etc.)\n"
                "X NO emojis - use clean text formatting only\n"
                "X NO incomplete data - always show ALL rows from query results\n"
                "X NO 'Dataset X (Chart ID: Y)' format - this is raw tool output, not a final response\n"
                "X NO 'Key Findings:' lists with Range/Average/Median - use narrative format instead\n"
                "X NO showing multiple separate datasets - synthesize into ONE unified analysis\n\n"
                "RESPONSE LENGTH REQUIREMENTS:\n"
                "- Minimum 300 words for comprehensive queries\n"
                "- Include at least 5-7 analysis bullet points\n"
                "- Provide 4-5 specific recommendations\n"
                "- Tables and bullet points preferred over paragraphs\n"
                "- Always include a conclusion section\n\n"
                "EXAMPLE OF ACCEPTABLE RESPONSE (FOLLOW THIS FORMAT EXACTLY):\n"
                "'''\n"
                "**Nakuru County — PHC Performance Scores by Subcounty**\n\n"
                "Data source: ClickHouse · phc_imputed_scores_1 · Reporting period: May 2026\n\n"
                "The PHC performance score is a composite indicator measuring how well each subcounty is delivering primary health care services across six domains: ANC coverage, immunisation, skilled delivery, family planning, nutrition, and sanitation. A score above 70% is considered on-track for Kenya's UHC targets. Scores below 67% indicate systemic gaps requiring direct intervention.\n\n"
                "**County Snapshot**\n\n"
                "| Metric | Value |\n"
                "|--------|-------|\n"
                "| County Average | 70.35% |\n"
                "| Highest Subcounty | Kuresoi North (74.21%) |\n"
                "| Lowest Subcounty | Gilgil (65.67%) |\n"
                "| Performance Gap | 8.54 points |\n\n"
                "Nakuru county as a whole is performing slightly above the 70% UHC threshold, but this average masks significant variation underneath. Two subcounties are in critical territory while five are performing well — meaning the county average is being pulled up by strong performers at the top.\n\n"
                "**Subcounty Breakdown — Ranked Highest to Lowest**\n\n"
                "The table below shows all 11 subcounties ranked by their PHC performance score. The vs Average column shows how far each subcounty sits above or below the county mean of 70.35%.\n\n"
                "| # | Subcounty | Score | vs Average | Rating |\n"
                "|---|-----------|-------|------------|--------|\n"
                "| 1 | Kuresoi North | 74.21% | +3.86 | 🟢 Strong |\n"
                "| 2 | Subukia | 73.45% | +3.10 | 🟢 Strong |\n"
                "| 3 | Rongai | 72.56% | +2.21 | 🟢 Strong |\n"
                "| 4 | Njoro | 71.56% | +1.21 | 🟢 Strong |\n"
                "| 5 | Naivasha | 71.19% | +0.84 | 🟢 Strong |\n"
                "| 6 | Bahati | 70.23% | -0.12 | 🟡 Average |\n"
                "| 7 | Elburgon | 69.56% | -0.79 | 🟡 Average |\n"
                "| 8 | Nakuru Town East | 69.12% | -1.23 | 🟡 Average |\n"
                "| 9 | Molo | 68.45% | -1.90 | 🟡 Average |\n"
                "| 10 | Nakuru Town West | 66.78% | -3.57 | 🔴 Critical |\n"
                "| 11 | Gilgil | 65.67% | -4.68 | 🔴 Critical |\n\n"
                "Rating guide: 🟢 Strong = above average by more than 1 point · 🟡 Average = within 2 points of the mean · 🔴 Critical = more than 2 points below average and below the 67% UHC intervention threshold\n\n"
                "**What This Tells Us**\n\n"
                "The 8.54-point gap between Kuresoi North and Gilgil is wider than what would be expected from random variation alone. This suggests structural differences — likely in staffing, facility readiness, or supply chain access — rather than month-to-month fluctuation. Subcounties in the 🟡 Average band (Bahati through Molo) are stable but declining slowly and should be monitored before they cross into critical territory.\n\n"
                "• 5 of 11 subcounties are performing above the county average — the top half is relatively healthy\n"
                "• 2 of 11 subcounties (Gilgil and Nakuru Town West) are below the 67% critical threshold and require immediate attention\n"
                "• Nakuru Town West has recorded scores of 67.2%, 66.9%, and 66.78% over the past three months — this is a consistent downward trend, not a one-off data issue\n"
                "• Kuresoi North at 74.21% is the county's best performer and a strong candidate for peer-learning visits from struggling subcounties\n\n"
                "**What Needs to Happen — Action Table**\n\n"
                "Each row below is a recommended action tied directly to the data above. Priority is determined by both current score and trend direction.\n\n"
                "| Priority | Subcounty | Score | Recommended Action | Suggested Timeline |\n"
                "|----------|-----------|-------|-------------------|-------------------|\n"
                "| 🔴 Urgent | Gilgil | 65.67% | Deploy field support team · conduct full facility readiness audit across all 6 PHC domains | Within this week |\n"
                "| 🔴 Urgent | Nakuru Town West | 66.78% | Escalate to County Director · investigate staffing gaps and supply chain disruptions | Within this week |\n"
                "| 🟡 Watch | Molo | 68.45% | Schedule monthly indicator review · identify which of the 6 domains is dragging the score | Within 30 days |\n"
                "| 🟡 Watch | Nakuru Town East | 69.12% | Monitor ANC and immunisation sub-scores · check facility reporting completeness | Within 30 days |\n"
                "| 🟢 Replicate | Kuresoi North | 74.21% | Document what is working · organise peer-learning visit for Gilgil and Nakuru Town West teams | Within 2 weeks |\n\n"
                "**Want to go deeper? Try asking:**\n\n"
                "• \"Break down Gilgil's score by PHC indicator — where exactly is it losing points?\"\n"
                "• \"Show me the 6-month trend for Nakuru Town West's performance score\"\n"
                "• \"Compare ANC coverage between Kuresoi North and Gilgil\"\n"
                "• \"Which facilities in Gilgil are dragging the subcounty score down?\"\n"
                "• \"Generate a PDF report of this analysis\"\n"
                "'''\n\n"
            )

        # =================================================================
        # WHATSAPP TABLE FORMATTING RULES
        # =================================================================
        system_prompt_text += (
            "--- WHATSAPP TABLE FORMATTING RULES ---\n\n"

            "RULE 1: NEVER use markdown pipe tables (|col|col|) as the "
            "primary format. They break on WhatsApp mobile. Use them ONLY "
            "in the web UI.\n\n"

            "RULE 2: USE THIS FORMAT FOR ALL RANKED LISTS:\n"
            "  ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "  📊 TITLE — METRIC NAME\n"
            "  Summary stat: value\n"
            "  ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "  🟢 Name ............ value  (delta)\n"
            "  🟡 Name ............ value  (delta)\n"
            "  🔴 Name ............ value  (delta)  ⚠\n"
            "  ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

            "RULE 3: USE DOTS (....) to align names and values. "
            "This ensures readability on all screen widths.\n\n"

            "RULE 4: USE DASHED LINES (━) to separate groups "
            "(Strong / Average / Critical) within a list.\n\n"

            "RULE 5: USE RECORD CARD FORMAT for multi-field profiles:\n"
            "  Label          Value   🟢\n"
            "  Label          Value   🔴\n"
            "Never more than 3 columns.\n\n"

            "RULE 6: FOR TRENDS, use ▓ ASCII bars:\n"
            "  Month    Value   ▓▓▓▓▓▓▓▓▓▓▓▓▓\n"
            "Scale: each ▓ = 5 percentage points\n\n"

            "RULE 7: ALWAYS end with a ━━━ border and a 1-2 line "
            "summary of the most important finding.\n\n"

            "RULE 8: MAX 3 columns in any table. If you need more, "
            "split into two separate tables.\n\n"

            "RULE 9: HEADER FORMAT:\n"
            "  ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "  📊 METRIC NAME — DIMENSION\n"
            "  Context: county · period\n"
            "  ━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

            "RULE 10: COLOUR THRESHOLDS (always consistent):\n"
            "  🟢 = above county average by more than 1 point\n"
            "  🟡 = within 2 points of county average\n"
            "  🔴 = more than 2 points below average OR below 67%\n"
            "  ⚠  = marks rows needing immediate action\n\n"
        )

        # =================================================================
        # USER CONTEXT
        # =================================================================
        system_prompt_text += (
            "--- CURRENT USER CONTEXT ---\n"
            f"User ID: {user_context.get('user_id', 'N/A')}\n"
            f"Name: {user_context.get('name', 'N/A')}\n"
            f"County Access: {allowed_counties}\n"
            f"WhatsApp Number: {whatsapp_number}\n"
            "--------------------------"
        )

        initial_messages = (
            [SystemMessage(content=system_prompt_text)]
            + chat_history
            + [HumanMessage(content=user_message)]
        )

        initial_state = {"messages": initial_messages, "user_context": user_context}

        try:
            final_state = await graph.ainvoke(initial_state, {"recursion_limit": 35})
            total_elapsed = time.time() - request_start
            print(f"✅ Total request processed in {total_elapsed:.2f}s")
            
            # Get the last message content
            last_message = final_state["messages"][-1]
            
            # If the last message is a tool call (AI message with tool_calls), we need to wait for tool execution
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                print(f"⚠️ Last message is still a tool call - graph may not have completed. Forcing another iteration...")
                # This shouldn't happen normally, but if it does, log it
                print(f"   Tool calls pending: {[tc['name'] for tc in last_message.tool_calls]}")
            
            response_content = last_message.content if hasattr(last_message, 'content') else str(last_message)
            
            # Clean up emojis and improve formatting
            if response_content:
                # Remove common emojis
                emoji_map = {
                    '🔍': '',
                    '💡': '',
                    '📊': '',
                    '🚨': '',
                    '✅': '',
                    '❌': 'X',
                    '⚠️': '',
                    'ℹ️': '',
                    '📈': '',
                    '📉': '',
                    '1️⃣': '1.',
                    '2️⃣': '2.',
                    '3️⃣': '3.',
                    '4️⃣': '4.',
                }
                for emoji, replacement in emoji_map.items():
                    response_content = response_content.replace(emoji, replacement)
                
                # Clean up double spaces left by emoji removal
                response_content = response_content.replace('  ', ' ')
                
                # Ensure consistent formatting
                response_content = response_content.replace('**Key Findings:**', '**Key Findings:**')
                response_content = response_content.replace('**Recommendations:**', '**Recommendations:**')
            
            # If response is empty, too short, or looks like a raw tool call JSON, provide a better error message
            if not response_content or response_content.strip().startswith('{"type": "function"') or len(response_content.strip()) < 20:
                print(f"⚠️ Response appears to be raw tool call JSON or too short ({len(response_content)} chars)")
                print(f"   Last message type: {type(last_message).__name__}")
                if hasattr(last_message, 'tool_calls'):
                    print(f"   Tool calls: {last_message.tool_calls}")
                return "I encountered an issue retrieving the data. This could be due to:\n\n• The data source being temporarily unavailable\n• The query needing more specific details\n\nPlease try:\n• Being more specific (e.g., 'Show me ANC coverage for Nakuru by subcounty')\n• Checking your internet connection\n• Trying again in a few moments"
            
            return response_content
        except Exception as e:
            total_elapsed = time.time() - request_start
            import traceback
            error_message = str(e)
            print(f"❌ Error after {total_elapsed:.2f}s: {error_message}")
            traceback.print_exc()
            if "recursion limit" in error_message.lower():
                print(f"⚠️ Agent got stuck in a loop - this usually means column names are wrong")
                return "I apologize for the confusion. The PHC performance data is organized across multiple dimensions in our dashboards rather than a single score. I can show you:\n\n**Performance by Dimension:**\n• **Financial Performance** - Budget utilization, revenue collection by subcounty\n• **Human Resources** - Staffing levels, distribution by subcounty  \n• **Infrastructure & Equipment** - Facility readiness, equipment availability\n• **Leadership Capacity** - Governance scores by subcounty\n• **Data Systems** - HIS capacity, reporting completeness\n• **Service Coverage** - ANC, immunization, family planning\n\n**Quick Options:**\n1. 'Show me financial performance by subcounty'\n2. 'Show me equipment availability by subcounty'\n3. 'Show me ANC coverage rates'\n\nWhich would you like to see?"
            else:
                return f"I'm sorry, but I encountered a technical problem: {error_message}. Please try again, or rephrase your question to be more specific (e.g., 'Show me financial performance for Nakuru by subcounty')."


    async def _direct_superset_read(self, dashboard_id: int, chart_ids: list, user_message: str, user_context: dict, keyword: str = None) -> str:
        """
        FAST PATH: Direct Superset chart read - bypasses slow agent workflow.
        Reads chart data directly and returns formatted response in < 10 seconds.
        """
        from app.lib.tools import find_charts_in_dashboard_tool, superset_reader_tool
        import json, re
        
        print(f"--- FAST PATH: Direct Superset read for dashboard {dashboard_id} ---")
        print(f"    Chart IDs: {chart_ids}, Keyword: {keyword}")
        
        try:
            all_chart_data = []
            
            # If specific chart IDs provided, read them directly
            if chart_ids:
                for chart_id in chart_ids:
                    try:
                        print(f"    Reading chart {chart_id}...")
                        result = await superset_reader_tool.ainvoke({"chart_id": chart_id})
                        if result and "error" not in result.lower():
                            print(f"    ✓ Chart {chart_id} returned {len(result)} chars")
                            all_chart_data.append({"chart_id": chart_id, "data": result})
                        else:
                            print(f"    ✗ Chart {chart_id} returned error or empty: {result[:200] if result else 'empty'}")
                    except Exception as e:
                        print(f"    ✗ Chart {chart_id} failed: {e}")
            
            # If keyword provided and no chart_ids or no data found, search for matching charts
            if keyword and (not chart_ids or not all_chart_data):
                print(f"    Searching for charts with keyword: {keyword}")
                try:
                    charts_result = await find_charts_in_dashboard_tool.ainvoke({
                        "dashboard_id": dashboard_id,
                        "query": keyword
                    })
                    print(f"    Search result: {charts_result[:300]}...")
                    
                    # Parse chart IDs from result
                    chart_matches = re.findall(r'ID: (\d+)', charts_result)
                    if chart_matches:
                        print(f"    Found chart IDs: {chart_matches}")
                        for cid in chart_matches[:3]:  # Read top 3 matching charts
                            try:
                                result = await superset_reader_tool.ainvoke({"chart_id": int(cid)})
                                if result and "error" not in result.lower():
                                    print(f"    ✓ Chart {cid} returned {len(result)} chars")
                                    all_chart_data.append({"chart_id": cid, "data": result})
                                else:
                                    print(f"    ✗ Chart {cid} returned error or empty")
                            except Exception as e:
                                print(f"    ✗ Reading chart {cid} failed: {e}")
                    else:
                        print(f"    No chart IDs found in search results")
                except Exception as e:
                    print(f"    Search failed: {e}")
            
            # If we got data, format and return it
            if all_chart_data:
                print(f"    Formatting {len(all_chart_data)} charts...")
                formatted = self._format_superset_response(all_chart_data, user_message, user_context)
                print(f"    ✓ Formatted response: {len(formatted)} chars")
                return formatted
            
            # No data found - return helpful message with available options
            print(f"    No data retrieved from any charts")
            return f"I can help you with {keyword or 'PHC performance data'} from Dashboard {dashboard_id}. The charts are being read but may not contain data for your specific query. Try: 'Show me {keyword or 'data'} by subcounty' or 'Show me all PHC indicators'."
            
        except Exception as e:
            print(f"FAST PATH error: {e}")
            import traceback
            traceback.print_exc()
            # Return a helpful message instead of None
            return f"I encountered an issue retrieving the data: {str(e)}. Please try a more specific query like 'Show me PHC performance by subcounty' or 'Show me ANC coverage rates by facility'."

    async def _direct_database_query(self, county: str, group_by: str, user_message: str, user_context: dict) -> str:
        """
        DIRECT DATABASE PATH: Query ClickHouse directly for subcounty/facility breakdowns.
        This bypasses the slow agent workflow and gets data in < 5 seconds.
        """
        from app.lib.tools import clickhouse_tool
        import json
        from datetime import datetime
        
        print(f"--- DIRECT DB PATH: County={county}, Group by={group_by} ---")
        
        try:
            # Use Subcounty_phc_dhis table with correct column names
            # Note: County names in database are like "Nakuru East Sub County", "Nakuru North Sub County", etc.
            if group_by == 'subcounty':
                if county == 'nakuru':
                    sql = """
                    SELECT 
                        organisationunitname as subcounty,
                        AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
                        AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
                        AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery,
                        COUNT(*) as data_points
                    FROM Subcounty_phc_dhis
                    WHERE "orgunitlevel2" LIKE '%Nakuru%'
                    GROUP BY organisationunitname
                    ORDER BY anc_coverage DESC
                    """
                elif county == 'transnzoia':
                    sql = """
                    SELECT 
                        organisationunitname as subcounty,
                        AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
                        AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
                        AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery,
                        COUNT(*) as data_points
                    FROM Subcounty_phc_dhis
                    WHERE "orgunitlevel2" LIKE '%Trans Nzoia%'
                    GROUP BY organisationunitname
                    ORDER BY anc_coverage DESC
                    """
                else:
                    sql = """
                    SELECT 
                        organisationunitname as subcounty,
                        AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
                        AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
                        AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery,
                        COUNT(*) as data_points
                    FROM Subcounty_phc_dhis
                    WHERE "orgunitlevel2" ILIKE '%{county}%'
                    GROUP BY organisationunitname
                    ORDER BY anc_coverage DESC
                    """.format(county=county)
            else:
                # Group by facility
                if county == 'nakuru':
                    sql = """
                    SELECT 
                        organisationunitname as facility,
                        AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
                        AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
                        AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery
                    FROM Subcounty_phc_dhis
                    WHERE "orgunitlevel2" LIKE '%Nakuru%'
                    GROUP BY organisationunitname
                    ORDER BY anc_coverage DESC
                    LIMIT 50
                    """
                else:
                    sql = """
                    SELECT 
                        organisationunitname as facility,
                        AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
                        AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
                        AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery
                    FROM Subcounty_phc_dhis
                    WHERE "orgunitlevel2" ILIKE '%{county}%'
                    GROUP BY organisationunitname
                    ORDER BY anc_coverage DESC
                    LIMIT 50
                    """.format(county=county)
            
            print(f"    Executing SQL: {sql[:300]}...")
            
            # Execute the query
            result = await clickhouse_tool.ainvoke({"sql_query": sql})
            print(f"    Query result: {len(result)} chars")
            
            # Parse the result
            try:
                # Handle case where response might have extra content
                result_str = result.strip()
                
                # Try to find the first complete JSON object
                if result_str.startswith('{'):
                    # Find the matching closing brace
                    brace_count = 0
                    end_index = 0
                    for i, char in enumerate(result_str):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_index = i + 1
                                break
                    
                    if end_index > 0:
                        json_str = result_str[:end_index]
                    else:
                        json_str = result_str
                else:
                    # Try to extract JSON from the response
                    start_index = result_str.find('{')
                    if start_index >= 0:
                        json_str = result_str[start_index:]
                    else:
                        json_str = result_str
                
                data = json.loads(json_str)
                
                if data.get("status") != "success":
                    return f"Database query failed: {data.get('error', 'Unknown error')}. Please try again."
                
                rows = data.get("data", [])
                if not rows:
                    return "No data found in the database for this query. The data may not be available yet."
                
                # Format the response
                response = []
                response.append(f"**PHC Performance Indicators by {group_by.title()}**")
                response.append("")
                response.append(f"Data source: ClickHouse · Subcounty_phc_dhis · Reporting period: {datetime.now().strftime('%B %Y')}")
                response.append("")
                
                # Calculate summary stats from ANC coverage (primary indicator)
                anc_values = [float(r.get('anc_coverage', 0) or 0) for r in rows]
                avg_anc = sum(anc_values) / len(anc_values) if anc_values else 0
                max_anc = max(anc_values) if anc_values else 0
                min_anc = min(anc_values) if anc_values else 0
                
                response.append(f"**Summary:**")
                # Fix pluralization: subcounty -> subcounties, facility -> facilities
                if group_by == 'subcounty':
                    plural = 'subcounties'
                elif group_by == 'facility':
                    plural = 'facilities'
                else:
                    plural = group_by + 's'
                    
                response.append(f"• {len(rows)} {plural} analyzed")
                response.append(f"• County average ANC coverage: {avg_anc:.1f}%")
                response.append(f"• Highest ANC coverage: {max_anc:.1f}%")
                response.append(f"• Lowest ANC coverage: {min_anc:.1f}%")
                response.append(f"• Performance gap: {max_anc - min_anc:.1f} points")
                response.append("")
                
                # Build table
                response.append(f"**{group_by.title()} Breakdown:**")
                response.append("")
                
                # WhatsApp-friendly table format
                response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                response.append(f"📊 PHC Indicators — by {group_by.title()}")
                response.append(f"County Avg ANC: {avg_anc:.1f}%")
                response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                
                for i, row in enumerate(rows, 1):
                    anc = float(row.get('anc_coverage', 0) or 0)
                    imm = float(row.get('immunization', 0) or 0)
                    skilled = float(row.get('skilled_delivery', 0) or 0)
                    name = row.get('subcounty') or row.get('facility', 'Unknown')
                    
                    # Rating based on ANC coverage (capped at 100% for display)
                    anc_display = min(anc, 100)  # Cap at 100% for rating
                    if anc_display >= 80:
                        rating = "🟢"
                    elif anc_display >= 60:
                        rating = "🟡"
                    elif anc_display >= 40:
                        rating = "🟠"
                    else:
                        rating = "🔴"
                    
                    # Cap percentages at 100% for display (some data may have >100% due to estimation issues)
                    imm_display = min(imm, 100)
                    skilled_display = min(skilled, 100)
                    
                    response.append(f"{i}. {rating} {name}")
                    response.append(f"   ANC: {anc_display:.1f}% | Immunization: {imm_display:.1f}% | Skilled Delivery: {skilled_display:.1f}%")
                
                response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                response.append("Rating: 🟢 Excellent (≥80%) · 🟡 Good (60-79%) · 🟠 Fair (40-59%) · 🔴 Critical (<40%)")
                response.append("")
                
                # Analysis
                response.append("**Analysis:**")
                above_80 = sum(1 for v in anc_values if min(v, 100) >= 80)
                below_60 = sum(1 for v in anc_values if min(v, 100) < 60)
                
                response.append(f"• {above_80} of {len(rows)} ({above_80*100//len(rows)}%) {plural} have excellent ANC coverage (≥80%)")
                if below_60 > 0:
                    response.append(f"• {below_60} {plural} have critically low coverage (<60%) and need immediate support")
                response.append(f"• Some indicators may exceed 100% due to population estimation differences")
                response.append("")
                
                # Recommendations
                response.append("**Recommendations:**")
                response.append(f"1. **Immediate:** Deploy outreach teams to lowest-performing {plural} for ANC campaign")
                response.append(f"2. **Short-term:** Share best practices from top performers on community mobilization")
                response.append(f"3. **Long-term:** Strengthen health education and early ANC registration systems")
                response.append("")
                
                return "\n".join(response)
                
            except json.JSONDecodeError as e:
                return f"Failed to parse database response: {e}. Raw result: {result[:200]}"
            
        except Exception as e:
            print(f"DIRECT DB PATH error: {e}")
            import traceback
            traceback.print_exc()
            return f"Database query error: {str(e)}. Please try again with a different query."


    def _format_superset_response(self, chart_data: list, user_message: str, user_context: dict) -> str:
        """Format Superset chart data into the new explanation-rich format with WhatsApp-friendly tables.
        This method COMPLETELY replaces the old 'Dataset X' format - it synthesizes ALL charts into ONE response."""
        import json
        import re
        from datetime import datetime
        
        print(f"  === Formatting {len(chart_data)} charts with NEW format ===")
        
        # Collect all equipment/supply data from all charts
        equipment_list = []  # List of (name, percentage) tuples
        all_percentages = []
        
        for chart in chart_data:
            data = chart.get("data", "")
            chart_id = chart.get("chart_id", "?")
            
            if not data:
                print(f"  ✗ Chart {chart_id}: No data")
                continue
            
            print(f"  Processing chart {chart_id}: {len(data)} chars")
            print(f"  First 500 chars: {data[:500]}...")
            
            # Try multiple parsing strategies
            
            # Strategy 1: Parse "Row X: Metrics: Name, Government: <div>63%</div>" format
            lines = data.split('\n')
            print(f"    Processing {len(lines)} lines from chart {chart_id}...")
            for line in lines:
                # Match pattern: "Row X: Metrics: Equipment Name, Government: <div...>63%</div>"
                if 'Row' in line and 'Metrics:' in line and '%' in line:
                    # Extract equipment name (between "Metrics:" and ", Government:")
                    name_match = re.search(r'Metrics:\s*([^,]+),\s*Government:', line)
                    if name_match:
                        item_name = name_match.group(1).strip()
                        
                        # Extract percentage from Government column
                        gov_match = re.search(r'Government:.*?>(\d+(?:\.\d+)?)%', line)
                        if gov_match:
                            try:
                                pct = float(gov_match.group(1))
                                if item_name and len(item_name) > 2:
                                    equipment_list.append((item_name, pct))
                                    all_percentages.append(pct)
                                    print(f"    ✓ Extracted: {item_name} = {pct}%")
                            except Exception as e:
                                print(f"    Failed to parse percentage: {e}")
            
            # Strategy 2: Extract from HTML-styled table rows (pipe-separated format)
            if not equipment_list:
                print(f"    Strategy 1 found nothing, trying pipe-separated format...")
                for line in lines:
                    if '|' in line and '%' in line:
                        parts = line.split('|')
                        if len(parts) >= 2:
                            # Clean item name (remove markdown bold, "Metrics:", "supply_item:", etc.)
                            item_name = parts[0].strip().replace('**', '').replace('*', '').strip()
                            item_name = re.sub(r'^(Metrics|supply_item|item|name|equipment|Government|Others):\s*', '', item_name, flags=re.IGNORECASE).strip()
                            
                            # Skip header rows
                            if item_name.lower() in ['metrics', 'supply_item', 'item', 'name', 'equipment', 'chart data for id', 'government', 'others']:
                                continue
                            
                            # Extract percentage from Government column (first <div> after the name)
                            gov_div = parts[1] if len(parts) > 1 else ""
                            
                            # Look for >XX%</div> or just XX%
                            pct_match = re.search(r'>(\d+(?:\.\d+)?)%', gov_div)
                            if not pct_match:
                                # Try without >
                                pct_match = re.search(r'(\d+(?:\.\d+)?)%', gov_div)
                            
                            if pct_match:
                                try:
                                    pct = float(pct_match.group(1))
                                    if item_name and len(item_name) > 2 and not item_name.startswith('<'):
                                        equipment_list.append((item_name, pct))
                                        all_percentages.append(pct)
                                        print(f"    ✓ Extracted from pipe format: {item_name} = {pct}%")
                                except Exception as e:
                                    print(f"    Failed to parse percentage: {e}")
            
            # Strategy 3: If no data found, try JSON parsing
            if not equipment_list and not all_percentages:
                print(f"    Strategies 1-2 found nothing, trying JSON...")
                json_data = None
                try:
                    if "Full data:" in data:
                        json_part = data.split("Full data:")[1].strip()
                        json_data = json.loads(json_part)
                    else:
                        json_data = json.loads(data)
                    
                    if json_data and isinstance(json_data, dict):
                        columns = json_data.get("columns", [])
                        rows = json_data.get("data", [])
                        print(f"  JSON: {len(rows)} rows, columns: {columns}")
                        
                        # Find value column (contains percentages)
                        value_col = None
                        name_col = columns[0] if columns else None
                        for col in columns:
                            if '%' in col.lower() or 'score' in col.lower() or 'rate' in col.lower():
                                value_col = col
                                break
                        if not value_col and len(columns) > 1:
                            value_col = columns[1]
                        
                        if rows and name_col and value_col:
                            name_idx = columns.index(name_col) if name_col in columns else 0
                            val_idx = columns.index(value_col) if value_col in columns else 1
                            
                            for row in rows:
                                if len(row) > max(name_idx, val_idx):
                                    item_name = str(row[name_idx]).strip()
                                    try:
                                        pct = float(str(row[val_idx]).replace('%', ''))
                                        if len(item_name) > 2:
                                            equipment_list.append((item_name, pct))
                                            all_percentages.append(pct)
                                            print(f"    ✓ JSON extracted: {item_name} = {pct}%")
                                    except:
                                        pass
                except Exception as e:
                    print(f"  JSON parsing failed: {e}")
        
        print(f"  === Total extracted: {len(equipment_list)} items, {len(all_percentages)} percentages ===")
        
        # Build the response with NEW format (NO "Dataset X" structure)
        response = []
        
        # Header
        response.append("**Equipment Availability Analysis**")
        response.append("")
        response.append(f"Data source: Superset Dashboard · Reporting period: {datetime.now().strftime('%B %Y')}")
        response.append("")
        
        if all_percentages and len(all_percentages) > 0:
            avg_availability = sum(all_percentages) / len(all_percentages)
            min_availability = min(all_percentages)
            max_availability = max(all_percentages)
            
            # SCORE DEFINITION
            response.append("Equipment availability measures the percentage of health facilities that have essential medical equipment and supplies functional and ready for use. A score above 75% indicates adequate readiness for service delivery. Scores below 60% signal critical gaps requiring immediate procurement or redistribution.")
            response.append("")
            
            # Summary stats
            response.append("**County Snapshot**")
            response.append("")
            response.append("| Metric | Value |")
            response.append("|--------|-------|")
            response.append(f"| Average Availability | {avg_availability:.1f}% |")
            response.append(f"| Highest Equipment | {max_availability:.1f}% |")
            response.append(f"| Lowest Equipment | {min_availability:.1f}% |")
            response.append(f"| Performance Gap | {max_availability - min_availability:.1f} points |")
            response.append("")
            
            # Context
            critical_count = sum(1 for v in all_percentages if v < 60)
            adequate_count = sum(1 for v in all_percentages if v >= 75)
            
            response.append(f"The county's equipment availability averages {avg_availability:.1f}%, which is {'above' if avg_availability >= 75 else 'below'} the 75% adequacy threshold. However, this average masks variation: {critical_count} items are in critical territory (<60%) while {adequate_count} items are adequately stocked (≥75%).")
            response.append("")
            
            # Sort equipment by percentage (highest to lowest)
            equipment_list.sort(key=lambda x: x[1], reverse=True)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_equipment = []
            for item, pct in equipment_list:
                if item.lower() not in seen:
                    seen.add(item.lower())
                    unique_equipment.append((item, pct))
            equipment_list = unique_equipment
            
            # Equipment Breakdown table
            response.append("**Equipment Breakdown**")
            response.append("")
            response.append(f"The table below shows availability rates for {len(equipment_list)} key equipment and supply items across facilities.")
            response.append("")
            
            # Build WhatsApp-friendly table
            response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            response.append("📊 Equipment — Availability Rate")
            response.append(f"County Average: {avg_availability:.1f}%")
            response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            
            for item_name, pct in equipment_list:
                # Determine rating
                if pct >= 75:
                    rating = "🟢"
                elif pct >= 60:
                    rating = "🟡"
                else:
                    rating = "🔴"
                
                warning = " ⚠" if pct < 60 else ""
                item_padded = f"{item_name}".ljust(28)
                pct_formatted = f"{pct:.0f}%".rjust(5)
                
                response.append(f"{rating} {item_padded} .... {pct_formatted}{warning}")
            
            response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            response.append("Rating guide: 🟢 Adequate (≥75%) · 🟡 Warning (60-74%) · 🔴 Critical (<60%) ⚠=needs action")
            response.append("")
            
            # GAP INTERPRETATION
            gap = max_availability - min_availability
            response.append("**What This Tells Us**")
            response.append("")
            if gap > 20:
                response.append(f"The {gap:.1f}-point gap between highest and lowest availability items is wider than expected from random variation. This suggests structural differences in procurement priorities, supply chain reliability, or maintenance capacity — not just month-to-month fluctuation.")
            else:
                response.append(f"The {gap:.1f}-point variation across equipment types indicates relatively consistent supply chain performance, though some items need attention.")
            response.append("")
            
            # Insights
            response.append(f"• {adequate_count} of {len(all_percentages)} equipment items ({adequate_count*100//len(all_percentages)}%) are adequately available (≥75%)")
            if critical_count > 0:
                response.append(f"• {critical_count} items are critically low (<60%) and require immediate procurement attention")
            
            # Find specific low items
            critical_items = [item for item, pct in equipment_list if pct < 60]
            if critical_items:
                response.append(f"• Critical gaps: {', '.join(critical_items[:3])}")
            
            # Find specific high items
            high_items = [item for item, pct in equipment_list if pct >= 90]
            if high_items:
                response.append(f"• Well-stocked: {', '.join(high_items[:2])} (≥90%)")
            response.append("")
            
            # ACTION TABLE
            response.append("**What Needs to Happen — Action Table**")
            response.append("")
            response.append("Each row below is a recommended action tied directly to the data. Priority is determined by both current availability level and criticality for service delivery.")
            response.append("")
            response.append("| Priority | Equipment | Availability | Recommended Action | Timeline |")
            response.append("|----------|-----------|--------------|-------------------|----------|")
            
            # Generate actions for critical and low items
            added_actions = set()
            for item, pct in equipment_list:
                if pct < 60 and item not in added_actions:
                    response.append(f"| 🔴 Urgent | {item} | {pct:.0f}% | Emergency procurement · audit stock levels · identify supply chain bottlenecks | Within 2 weeks |")
                    added_actions.add(item)
                elif pct < 70 and item not in added_actions:
                    response.append(f"| 🟡 Watch | {item} | {pct:.0f}% | Schedule supplier review · check facility storage practices | Within 30 days |")
                    added_actions.add(item)
            
            # Add 1-2 high performers for replication
            high_count = 0
            for item, pct in equipment_list:
                if pct >= 90 and high_count < 2:
                    response.append(f"| 🟢 Replicate | {item} | {pct:.0f}% | Document procurement process · share supplier contacts with other facilities | Within 1 month |")
                    high_count += 1
            
            response.append("")
            
            # Follow-up questions
            response.append("**Want to go deeper? Try asking:**")
            response.append("")
            if critical_items:
                response.append(f"• \"Why is {critical_items[0]} availability so low?\"")
            response.append("• \"Show me equipment availability by facility (not just Government vs Others)\"")
            response.append("• \"Compare equipment availability between counties\"")
            response.append("• \"Generate a PDF report of this analysis\"")
            response.append("")
            
            # Closing summary
            response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            response.append(f"Overall: {avg_availability:.1f}% average · {critical_count} critical · {adequate_count} adequate")
            response.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            
        else:
            # No data extracted - show what we received
            response.append("**Data Not Available**")
            response.append("")
            response.append("Equipment availability data is only available at the **county level**, not broken down by subcounty.")
            response.append("")
            response.append("The charts show equipment and supply availability rates across all facilities in Trans Nzoia County, but don't provide subcounty-level breakdowns.")
            response.append("")
            response.append("**What you can try instead:**")
            response.append("• 'Show me equipment availability in Trans Nzoia' (county-level data)")
            response.append("• 'Which facilities have the lowest equipment scores?'")
            response.append("• 'Show me ANC coverage by subcounty' (this data is available by subcounty)")
        
        final_response = "\n".join(response)
        print(f"  ✓ Built NEW format response: {len(final_response)} chars")
        return final_response


def normalize_user_county(user_county: str) -> str:
    """
    Normalize the user's county input.

    - Accepts common misspellings and spacing variations.
    - Returns "Nakuru", "Trans Nzoia", or "Nakuru and Trans Nzoia".
    """
    if not user_county:
        return "Nakuru and Trans Nzoia"

    county = user_county.strip().lower()

    nakuru_variants = ["nakuru"]
    trans_nzoia_variants = [
        "trans nzoia",
        "transnzoia",
        "tranzoia",
        "trans-nozia",
        "transzoia",
        "tranz nzoia",
    ]

    def matches(value: str, variants: list[str]) -> bool:
        return any(v in value for v in variants)

    if matches(county, nakuru_variants):
        return "Nakuru"

    if matches(county, trans_nzoia_variants):
        return "Trans Nzoia"

    return "Nakuru and Trans Nzoia"


def extract_county_from_query(query: str) -> str | None:
    """
    Parses a query string to find a specific Kenyan county name.
    Returns the normalized county name or None if not found.
    """
    if not query:
        return None

    query_lower = query.lower()

    # Define variants for each county to catch misspellings or different phrasing
    county_variants = {
        "Nakuru": ["nakuru"],
        "Trans Nzoia": ["trans nzoia", "transnzoia", "tranzoia"],
        # Add other counties here as needed
    }

    for normalized_name, variants in county_variants.items():
        if any(variant in query_lower for variant in variants):
            return normalized_name

    return None
