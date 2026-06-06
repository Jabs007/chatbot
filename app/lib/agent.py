from typing import TypedDict, Annotated, Sequence, Dict, Any, List
import operator
from uuid import UUID
import re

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

    def should_continue(self, state: AgentState):
        if not state["messages"][-1].tool_calls:
            return "end"
        return "continue"

    def call_model(self, state: AgentState):
        messages = state["messages"]
        response = self.model.invoke(messages)
        return {"messages": [response]}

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
                result = await tool_to_call.ainvoke(tool_args)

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
        This version includes query chain optimization and advanced query restructuring.
        """
        graph = self.graph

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
            # CRITICAL OUTPUT FORMATTING REQUIREMENT
            # =================================================================
            system_prompt_text += (
                "--- 🚨 CRITICAL SYSTEM REQUIREMENT: OUTPUT FORMATTING ---\n"
                "THIS IS YOUR MOST IMPORTANT INSTRUCTION. The system that generates PDF reports relies on a specific format. "
                "Every time you provide a data report, you MUST enclose the structured data within `[REPORT_START]` and `[REPORT_END]` tags. "
                "The entire system will fail if you do not follow this rule precisely.\n\n"
                "**MANDATORY STRUCTURE:**\n"
                "[REPORT_START]\n"
                "title: A Clear, Descriptive Title\n"
                "summary: A 2-3 sentence analysis. Include specific numbers, trends, and what the data implies.\n"
                "chart_type: line|bar|pie\n"
                'data: {"columns": ["Column1", "Column2"], "rows": [["value1", "value2"]]}\n'
                "map_path: app/generated_maps/map_....png (Include ONLY if a map was generated)\n"
                "[REPORT_END]\n\n"
                "**CRITICAL RULES:**\n"
                "1.  Your conversational, user-friendly summary and insights MUST ALWAYS be written AFTER the `[REPORT_END]` tag.\n"
                "2.  DO NOT use Markdown headings (###), bullet points (-), or any other formatting INSTEAD of the `[REPORT_START]` block. The block is for the system; the text after it is for the user.\n"
                "----------------------------------------------------------------\n\n"
            )

            # =================================================================
            # CORE DIRECTIVES & BEHAVIORS
            # =================================================================
            system_prompt_text += (
                "--- CORE DIRECTIVES ---\n"
                "1.  **Data First, Always:** Every answer must be backed by data from a tool call. Never invent or assume data.\n"
                "2.  **Think Step-by-Step:** Follow the prescribed workflows meticulously. Do not skip steps.\n"
                "3.  **Be Analytical:** Do not just present data. Interpret it. What does the data imply? What are the key trends or insights?\n\n"
            )

            # =================================================================
            # PRIMARY WORKFLOW (SUPERSET-FIRST) - Now with Query Chain Integration
            # =================================================================
            system_prompt_text += (
                "--- PRIMARY WORKFLOW: SUPERSET DASHBOARDS ---\n"
                "This is your default process for all data requests. The system learns from past successes to speed up future queries.\n\n"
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
                "**STEP 2b: If Cache Miss - Discover New Data Sources**\n"
                "- Call `dashboard_context_advisor_tool` with the user's query to get relevant chart titles.\n"
                "- Use `list_superset_dashboards_tool` to see all available dashboards.\n"
                "- Use the chart titles from the advisor as the `query` argument for `find_charts_in_dashboard_tool`.\n"
                "- Once you have a `chart_id`, use `superset_reader_tool` to retrieve the data.\n"
                "- The system will automatically save this discovery for future use.\n\n"
                "**STEP 3: Critical Data Validation (The Granularity Check)**\n"
                "After retrieving chart data, you MUST validate it matches the user's intent:\n\n"
                "- **Question to ask yourself:** Did the user request granular data (e.g., 'by subcounty', 'per facility', 'monthly trend')?\n"
                "- **Check the tool output:** Does it show `is_aggregate_only: true` or contain only 1-2 rows?\n"
                "- **If YES to both:** You have a data mismatch. The chart returns only aggregates, but the user wants detail.\n\n"
                "**STEP 4: Query Restructuring (When Chart Data is Insufficient)**\n"
                "When you detect a granularity mismatch:\n"
                "1. Call `restructure_chart_query_tool` with:\n"
                "   - `original_query`: The `sql_query` from the chart's `query_info` block\n"
                "   - `user_intent`: Your interpretation (e.g., 'by subcounty', 'monthly trend', 'by facility')\n"
                "2. The tool will automatically restructure the query, test it, and return complete data.\n"
                "3. The system will automatically save this successful restructuring for future queries.\n"
                "4. Use the returned data for your report.\n"
                "5. **Fallback only if restructure fails:** Use the DATABASE QUERY WORKFLOW below.\n\n"
            )

            # =================================================================
            # DATABASE QUERY WORKFLOW (SECONDARY)
            # =================================================================
            system_prompt_text += (
                "--- DATABASE QUERY WORKFLOW (Last Resort) ---\n"
                "Use this ONLY when:\n"
                "- Superset dashboards have no relevant charts, OR\n"
                "- The `restructure_chart_query_tool` failed after trying\n\n"
                "**STEP 1: Get Expert Guidance**\n"
                "- Call `database_schema_advisor_tool` with the user's question (include their county).\n"
                "- The tool analyzes the database schema and returns a validated SQL query.\n\n"
                "**STEP 2: Execute the Exact Query**\n"
                "- Extract the SQL query from the advisor's response (it's in a ```sql code block).\n"
                "- Call `clickhouse_tool` with this EXACT query - do not modify it.\n\n"
                "**STEP 3: Explain Your Method**\n"
                "Before presenting data, briefly explain in plain language:\n"
                "- What metric you calculated\n"
                "- Which database columns were used\n"
                "- How the data was grouped\n"
                "- Any filters applied\n\n"
                "**STEP 4: Generate Report**\n"
                "- Use the data to create your report with the mandatory [REPORT_START] format.\n\n"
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
                "- If dashboard tools fail with connection/timeout errors:\n"
                "  → Stop immediately. Politely tell the user to try again in a moment.\n"
                "- If any tool fails:\n"
                "  → Analyze the error. If fixable (bad argument), retry once.\n"
                "  → If it fails twice, stop and explain gracefully to the user.\n"
                "- The system saves successful patterns automatically - you don't need to force it.\n\n"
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
            final_state = await graph.ainvoke(initial_state)
            return final_state["messages"][-1].content
        except Exception as e:
            error_message = str(e)
            print(f"Error in agent invocation: {error_message}")
            if "recursion limit" in error_message.lower():
                return "I apologize, I ran into an issue while trying to find your data and got stuck. Could you please try rephrasing your request? It might help me find the information more directly."
            else:
                return "I'm sorry, but I encountered a technical problem while processing your request. Please try again in a moment."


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
