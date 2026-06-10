import random
import clickhouse_connect
from datetime import datetime, date
import time

random.seed(42)

NAKURU_SUB_COUNTIES = [
    "Nakuru Town East", "Nakuru Town West", "Bahati", "Gilgil",
    "Subukia", "Naivasha", "Kuresoi North", "Kuresoi South",
    "Molo", "Njoro", "Rongai",
]
TRANS_NZOIA_SUB_COUNTIES = ["Kiminini", "Saboti", "Cherangany", "Kwanza", "Endebess"]

HF_LEVELS = ["Dispensary", "Health Centre", "Hospital", "Medical Centre"]
HF_OWNERS = ["Government", "Mission FBO", "Private", "NGO"]
MANAGING_AUTHORITIES = ["MOH", "Mission", "Private", "NGO"]
LEVELS_OF_CARE = ["Primary", "Secondary", "Tertiary"]
WARDS_BY_SUBCOUNTY = {
    "Njoro": ["Njoro", "Lare", "Mau Narok"],
    "Molo": ["Molo", "Mariashoni", "Elburgon"],
    "Nakuru Town East": ["Biashara", "Kivumbini", "Nakuru East"],
    "Nakuru Town West": ["Barut", "London", "Shabab"],
    "Bahati": ["Bahati", "Kabatini", "Dundori"],
    "Gilgil": ["Gilgil", "Elementaita", "Mbaruk"],
    "Subukia": ["Subukia", "Waseges"],
    "Naivasha": ["Naivasha", "Maai Mahiu", "Maraigushu"],
    "Kuresoi North": ["Kuresoi", "Tinet", "Sirikwa"],
    "Kuresoi South": ["Amalo", "Tendeno", "Keringet"],
    "Rongai": ["Rongai", "Soin", "Mosop"],
    "Kiminini": ["Kiminini", "Waitaluk", "Sirende"],
    "Saboti": ["Saboti", "Matisi", "Makutano"],
    "Cherangany": ["Cherangany", "Soko", "Moisbridge"],
    "Kwanza": ["Kwanza", "Kapomboi", "Kinyoro"],
    "Endebess": ["Endebess", "Kapsir", "Misemwa"],
}

MONTHS = [f"2024-{str(m).zfill(2)}" for m in range(1, 13)]


def generate_facility_name(sub_county, idx):
    prefixes = ["St. Mary's", "St. Joseph", "St. John", "Our Lady", "Mt. Sinai",
                "Bethesda", "New Life", "Mercy", "Hope", "Faith",
                "Mariakani", "PCEA", "ACK", "Mission", "County"]
    types = ["Health Centre", "Dispensary", "Hospital", "Clinic", "Medical Centre"]
    name = f"{sub_county} {['Central','North','South','East','West','Rural','Urban'][idx % 7]} Health Facility"
    return name


def generate_score(mean=65, std=15):
    return max(0, min(100, round(random.gauss(mean, std), 2)))


def main():
    client = clickhouse_connect.get_client(
        host="localhost", port=8123, username="default", password="iconic2003", database="default"
    )

    # Drop and recreate tables
    print("Creating tables...")
    client.command("DROP TABLE IF EXISTS phc_imputed_scores_1")
    client.command("DROP TABLE IF EXISTS Subcounty_phc_dhis")
    client.command("DROP TABLE IF EXISTS geojson_features_output")

    client.command("""
        CREATE TABLE phc_imputed_scores_1 (
            Sub_County String,
            County String,
            Ward String,
            Facility_Name String,
            hf_level String,
            hf_owner String,
            Managing_authority String,
            Level_of_care String,
            month_name String,
            yearmonth String,
            Date Date,
            score_label String,
            overall_score Float64,
            anc_coverage Float64,
            immunization_coverage Float64,
            family_planning Float64,
            skilled_delivery Float64,
            pit_latrine_coverage Float64,
            health_worker_density Float64,
            essential_meds_availability Float64,
            maternal_health_score Float64,
            child_health_score Float64,
            hiv_treatment_success Float64,
            tb_treatment_success Float64,
            malaria_prevention Float64,
            nutrition_score Float64,
            sanitation_score Float64
        ) ENGINE = MergeTree()
        ORDER BY (County, Sub_County, month_name)
    """)

    client.command("""
        CREATE TABLE Subcounty_phc_dhis (
            Sub_County String,
            County String,
            month_name String,
            anc_visits UInt32,
            immunization_doses UInt32,
            family_planning_acceptors UInt32,
            skilled_deliveries UInt32,
            outpatient_visits UInt32,
            malaria_cases UInt32,
            hiv_tests UInt32,
            tb_screened UInt32
        ) ENGINE = MergeTree()
        ORDER BY (County, Sub_County, month_name)
    """)

    client.command("""
        CREATE TABLE geojson_features_output (
            Sub_County String,
            County String,
            ShapeName String,
            geometry String
        ) ENGINE = MergeTree()
        ORDER BY (County, Sub_County)
    """)

    # Seed data
    print("Seeding phc_imputed_scores_1...")
    data = []
    facility_counter = 0
    for county, sub_counties in [("Nakuru County", NAKURU_SUB_COUNTIES),
                                   ("Trans Nzoia County", TRANS_NZOIA_SUB_COUNTIES)]:
        for sub_county in sub_counties:
            facilities_per_sc = random.randint(6, 12)
            wards = WARDS_BY_SUBCOUNTY.get(sub_county, [sub_county])
            for f in range(facilities_per_sc):
                facility_name = generate_facility_name(sub_county, facility_counter)
                facility_counter += 1
                ward = random.choice(wards)
                hf_level = random.choice(HF_LEVELS)
                hf_owner = random.choice(HF_OWNERS)
                managing_auth = random.choice(MANAGING_AUTHORITIES)
                level_of_care = "Primary" if hf_level in ["Dispensary", "Health Centre"] else random.choice(LEVELS_OF_CARE)

                base_score = generate_score(65, 12)

                for month in MONTHS:
                    month_date = date(2024, int(month.split("-")[1]), 1)
                    monthly_variation = random.uniform(-5, 5)
                    overall = max(0, min(100, round(base_score + monthly_variation, 2)))
                    score_label = "High" if overall >= 70 else ("Medium" if overall >= 40 else "Low")

                    data.append((
                        sub_county, county, ward, facility_name,
                        hf_level, hf_owner, managing_auth, level_of_care,
                        month, month, month_date, score_label, overall,
                        generate_score(60, 15), generate_score(70, 12),
                        generate_score(55, 18), generate_score(65, 14),
                        generate_score(50, 20), generate_score(45, 15),
                        generate_score(60, 10), generate_score(62, 13),
                        generate_score(58, 16), generate_score(75, 10),
                        generate_score(70, 12), generate_score(55, 15),
                        generate_score(52, 18), generate_score(48, 14),
                    ))

    print(f"  Inserting {len(data)} rows...")
    client.insert(
        "phc_imputed_scores_1",
        data,
        column_names=[
            "Sub_County", "County", "Ward", "Facility_Name",
            "hf_level", "hf_owner", "Managing_authority", "Level_of_care",
            "month_name", "yearmonth", "Date", "score_label", "overall_score",
            "anc_coverage", "immunization_coverage", "family_planning",
            "skilled_delivery", "pit_latrine_coverage", "health_worker_density",
            "essential_meds_availability", "maternal_health_score",
            "child_health_score", "hiv_treatment_success", "tb_treatment_success",
            "malaria_prevention", "nutrition_score", "sanitation_score",
        ],
    )

    print("Seeding Subcounty_phc_dhis...")
    dhis_data = []
    for county, sub_counties in [("Nakuru County", NAKURU_SUB_COUNTIES),
                                   ("Trans Nzoia County", TRANS_NZOIA_SUB_COUNTIES)]:
        for sub_county in sub_counties:
            base_pop = random.randint(80000, 200000)
            for month in MONTHS:
                seasonal = 1 + random.uniform(-0.3, 0.3)
                dhis_data.append((
                    sub_county, county, month,
                    int(base_pop * 0.08 * seasonal),
                    int(base_pop * 0.12 * seasonal),
                    int(base_pop * 0.05 * seasonal),
                    int(base_pop * 0.04 * seasonal),
                    int(base_pop * 0.3 * seasonal),
                    int(base_pop * 0.02 * seasonal),
                    int(base_pop * 0.15 * seasonal),
                    int(base_pop * 0.03 * seasonal),
                ))

    print(f"  Inserting {len(dhis_data)} rows...")
    client.insert(
        "Subcounty_phc_dhis",
        dhis_data,
        column_names=[
            "Sub_County", "County", "month_name",
            "anc_visits", "immunization_doses", "family_planning_acceptors",
            "skilled_deliveries", "outpatient_visits", "malaria_cases",
            "hiv_tests", "tb_screened",
        ],
    )

    print("Seeding geojson_features_output...")
    geo_data = []
    for county, sub_counties in [("Nakuru County", NAKURU_SUB_COUNTIES),
                                   ("Trans Nzoia County", TRANS_NZOIA_SUB_COUNTIES)]:
        for sub_county in sub_counties:
            geo_data.append((
                sub_county, county, sub_county,
                '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}',
            ))

    print(f"  Inserting {len(geo_data)} rows...")
    client.insert(
        "geojson_features_output",
        geo_data,
        column_names=["Sub_County", "County", "ShapeName", "geometry"],
    )

    print("Verifying...")
    for table in ["phc_imputed_scores_1", "Subcounty_phc_dhis", "geojson_features_output"]:
        result = client.query(f"SELECT count() FROM {table}")
        print(f"  {table}: {result.result_rows[0][0]} rows")

    print("Done! Data seeded successfully.")


if __name__ == "__main__":
    main()
