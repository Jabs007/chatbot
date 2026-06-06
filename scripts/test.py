"""
Examples and testing code for PDF generator
"""

import json
from app.lib.pdf_generator import validate_and_generate_pdf

# ============================================================================
# EXAMPLE 1: LINE CHART REPORT
# ============================================================================

line_chart_example = {
    "title": "Leadership Capacity Trends for Nakuru County",
    "summary": "Overall leadership capacity has shown improvement since June 2024. "
    "After reaching a low point in June (66.33%), there has been a steady "
    "recovery with scores increasing to 77.83% by August. This indicates "
    "positive progress in leadership development initiatives.",
    "table": {
        "columns": ["Month", "Leadership Score", "Change from Previous"],
        "rows": [
            ["February 2024", "82.39%", "-"],
            ["May 2024", "70.50%", "-11.89%"],
            ["June 2024", "66.33%", "-4.17%"],
            ["July 2024", "68.94%", "+2.61%"],
            ["August 2024", "77.83%", "+8.89%"],
        ],
    },
    "chart": {
        "type": "line",
        "x": "Month",
        "y": "Score",
        "data": [
            {"Month": "Feb", "Score": 82.39},
            {"Month": "May", "Score": 70.50},
            {"Month": "Jun", "Score": 66.33},
            {"Month": "Jul", "Score": 68.94},
            {"Month": "Aug", "Score": 77.83},
        ],
    },
}


# ============================================================================
# EXAMPLE 2: BAR CHART REPORT
# ============================================================================

bar_chart_example = {
    "title": "ANC Visit Coverage by County - Q3 2024",
    "summary": "Analysis of Antenatal Care (ANC) visit coverage across five counties "
    "in Q3 2024 shows significant variation. Nairobi leads with 89.5% coverage, "
    "while Turkana has the lowest at 54.2%. This highlights the need for "
    "targeted interventions in underperforming regions.",
    "table": {
        "columns": ["County", "Coverage (%)", "Target (%)", "Gap"],
        "rows": [
            ["Nairobi", "89.5%", "90%", "-0.5%"],
            ["Mombasa", "78.3%", "90%", "-11.7%"],
            ["Kisumu", "72.1%", "90%", "-17.9%"],
            ["Nakuru", "68.4%", "90%", "-21.6%"],
            ["Turkana", "54.2%", "90%", "-35.8%"],
        ],
    },
    "chart": {
        "type": "bar",
        "x": "County",
        "y": "Coverage",
        "data": [
            {"County": "Nairobi", "Coverage": 89.5},
            {"County": "Mombasa", "Coverage": 78.3},
            {"County": "Kisumu", "Coverage": 72.1},
            {"County": "Nakuru", "Coverage": 68.4},
            {"County": "Turkana", "Coverage": 54.2},
        ],
    },
}


# ============================================================================
# EXAMPLE 3: PIE CHART REPORT
# ============================================================================

pie_chart_example = {
    "title": "Healthcare Facility Distribution in Nairobi",
    "summary": "Nairobi's healthcare infrastructure consists of 1,245 facilities across "
    "four categories. Public health centers form the largest segment (45%), "
    "followed by private clinics (30%). This distribution reflects the mixed "
    "public-private healthcare delivery model in the capital.",
    "table": {
        "columns": ["Facility Type", "Count", "Percentage"],
        "rows": [
            ["Public Health Centers", "560", "45%"],
            ["Private Clinics", "374", "30%"],
            ["Hospitals", "186", "15%"],
            ["Specialized Centers", "125", "10%"],
        ],
    },
    "chart": {
        "type": "pie",
        "x": "Facility Type",
        "y": "Percentage",
        "data": [
            {"label": "Public Health Centers", "value": 45},
            {"label": "Private Clinics", "value": 30},
            {"label": "Hospitals", "value": 15},
            {"label": "Specialized Centers", "value": 10},
        ],
    },
}


# ============================================================================
# TESTING FUNCTION
# ============================================================================


def test_pdf_generation():
    """Test PDF generation with all three chart types"""

    test_cases = [
        ("line", line_chart_example, "+254712345678"),
        ("bar", bar_chart_example, "+254723456789"),
        ("pie", pie_chart_example, "+254734567890"),
    ]

    print("=" * 70)
    print("TESTING PDF GENERATION")
    print("=" * 70)

    for chart_type, example_data, phone in test_cases:
        print(f"\n📊 Testing {chart_type.upper()} chart report...")
        print("-" * 70)

        # Convert to JSON string
        json_data = json.dumps(example_data)

        # Generate PDF
        success, result = validate_and_generate_pdf(
            json_data=json_data, whatsapp_number=phone, output_dir="app/generated_pdfs"
        )

        if success:
            print(f"✅ SUCCESS: PDF generated at {result}")
        else:
            print(f"❌ FAILED: {result}")

        print("-" * 70)

    print("\n" + "=" * 70)
    print("TESTING COMPLETE")
    print("=" * 70)


from app.models.db import db_config
import asyncio


async def test_database_performance():
    """Test raw database performance"""
    import time
    from sqlalchemy import text

    print("--- Testing database performance ---")

    async with db_config.get_session() as session:
        # Test 1: Simple query to check connectivity
        start = time.time()
        result = await session.execute(text("SELECT 1"))
        simple_query_time = time.time() - start
        print(f"✓ Simple SELECT 1 time: {simple_query_time:.2f}s")

        # Test 2: Check if user exists
        start = time.time()
        result = await session.execute(
            text("SELECT id, name FROM users WHERE id = :id"),
            {"id": "c335153b-8ed2-4670-93cd-195bf386d24c"},
        )
        user = result.first()
        select_time = time.time() - start
        print(f"✓ User SELECT time: {select_time:.2f}s")
        print(f"  User found: {user is not None}")

        if user:
            # Test 3: Simple update
            start = time.time()
            await session.execute(
                text("UPDATE users SET last_active_at = NOW() WHERE id = :id"),
                {"id": "c335153b-8ed2-4670-93cd-195bf386d24c"},
            )
            await session.commit()
            update_time = time.time() - start
            print(f"✓ Simple UPDATE time: {update_time:.2f}s")

    print("--- Database test complete ---")


# Call this function somewhere in your code to test


async def diagnose_connection_issue():
    """Diagnose why database connections are slow"""
    import time
    from sqlalchemy import text

    print("--- Diagnosing database connection issues ---")

    # Test 1: Raw connection time
    start = time.time()
    async with db_config.get_session() as session:
        connection_time = time.time() - start
        print(f"✓ Session creation time: {connection_time:.2f}s")

        # Test 2: First query (includes any lazy loading)
        start = time.time()
        result = await session.execute(text("SELECT 1"))
        first_query_time = time.time() - start
        print(f"✓ First query time: {first_query_time:.2f}s")

        # Test 3: Second query (should be faster if connection is pooled)
        start = time.time()
        result = await session.execute(text("SELECT 2"))
        second_query_time = time.time() - start
        print(f"✓ Second query time: {second_query_time:.2f}s")

    print("--- Connection diagnosis complete ---")

    # Check database URL (mask password for security)
    db_url = db_config.DATABASE_URL
    if "@" in db_url:
        # Mask password in output
        parts = db_url.split("@")
        auth_part = parts[0]
        if ":" in auth_part:
            user_pass = auth_part.split(":")
            if len(user_pass) > 2:  # postgresql://user:pass@host
                masked_url = f"postgresql://{user_pass[0]}:****@{parts[1]}"
            else:
                masked_url = db_url
        else:
            masked_url = db_url
    else:
        masked_url = db_url

    print(f"Database URL: {masked_url}")


# Also add this to check current pool status
async def check_pool_status():
    """Check connection pool status"""
    print("--- Connection pool status ---")
    print(f"Pool size: {db_config.async_engine.pool.size()}")
    print(f"Checked out: {db_config.async_engine.pool.checkedout()}")
    print(f"Checked in: {db_config.async_engine.pool.checkedin()}")


async def main():
    await test_database_performance()
    await diagnose_connection_issue()
    await check_pool_status()


if __name__ == "__main__":
    asyncio.run(main())
