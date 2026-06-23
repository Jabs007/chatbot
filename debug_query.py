import clickhouse_connect

client = clickhouse_connect.get_client(
    host='91.99.67.159',
    port=8123,
    username='default',
    password='Statsspeak@123'
)

# Check what counties exist
print("=== Distinct counties ===")
result = client.query('SELECT DISTINCT "orgunitlevel2" FROM Subcounty_phc_dhis LIMIT 20')
for row in result.result_rows:
    print(row[0])

# Check Nakuru data with LIKE
print("\n=== Nakuru subcounties (using LIKE) ===")
result = client.query('SELECT DISTINCT "organisationunitname" FROM Subcounty_phc_dhis WHERE "orgunitlevel2" LIKE \'%Nakuru%\' LIMIT 20')
for row in result.result_rows:
    print(row[0])

# Check if data exists for Nakuru
print("\n=== Sample Nakuru data ===")
result = client.query('SELECT "organisationunitname", "Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks" FROM Subcounty_phc_dhis WHERE "orgunitlevel2" LIKE \'%Nakuru%\' LIMIT 10')
for row in result.result_rows:
    print(f"{row[0]}: {row[1]}")

# Test the actual query
print("\n=== Test aggregation query ===")
sql = '''
SELECT 
    organisationunitname as subcounty,
    AVG("Proportion_of_clients_with_1st_ANC_contact_at_12_or_less_weeks") as anc_coverage,
    AVG("Proportion_of_children_under_one_year_who_are_fully_immunized") as immunization,
    AVG("pc_of_Deliveries_conducted_by_Skilled_Birth_Attendants") as skilled_delivery
FROM Subcounty_phc_dhis
WHERE "orgunitlevel2" LIKE '%Nakuru%'
GROUP BY organisationunitname
ORDER BY anc_coverage DESC
LIMIT 15
'''
result = client.query(sql)
print(f"Found {len(result.result_rows)} subcounties")
for row in result.result_rows:
    print(f"{row[0]}: ANC={row[1]:.1f}%, Imm={row[2]:.1f}%, Skilled={row[3]:.1f}%")