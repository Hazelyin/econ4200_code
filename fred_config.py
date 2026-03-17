"""
Mapping from BEA-style industry names to FRED/BLS CES series IDs
for the employment robustness check.

This is used together with data_config.industry_class to assign
each employment series to:
- tradable (1) vs non-tradable (0), and
- exposure group: high / medium / low / None (control).

Only series listed here are used in the robustness check. Any
mapping whose series ID does not exist as a CSV file in the
employment_* folders is skipped with a warning.
"""

fred_map = {
    # --- HIGH exposure (340B / 160B lists, 25% tariff, early trade war) ---
    "Computer and electronic products": "CES3133400001",
    "Electrical equipment, appliances, and components": "CES3133500001",
    "Machinery": "CES3133300001",
    "Primary metals": "CES3133100001",
    "Fabricated metal products": "CES3133200001",

    # --- MEDIUM exposure (2000B list, later broader tariff coverage) ---
    "Furniture and related products": "CES3133700001",
    "Plastics and rubber products": "CES3232600001",
    "Nonmetallic mineral products": "CES3132700001",
    "Textile mills and textile product mills": "CES3231400001",
    "Paper products": "CES3232200001",

    # Also widely covered in the 200B list (may be excluded from RVA sample)
    "Miscellaneous manufacturing": "CES3133900001",

    # --- LOW exposure (minimal or indirect tariff exposure) ---
    "Mining, except oil and gas": "CES1021200001",
    "Oil and gas extraction": "CES1021100001",
    "Wood products": "CES3132100001",
    "Printing and related support activities": "CES3232300001",
    "Petroleum and coal products": "CES3232400001",

    # ===== NON-TRADABLE INDUSTRIES (Control group) =====
    "Support activities for mining": "CES1021300001",
    "Utilities": "CES4422000001",
    "Construction": "CES2000000001",
    "Wholesale trade": "CES4142000001",
    "Motor vehicle and parts dealers": "CES4244100001",
    "Food and beverage stores": "CES4244500001",
    "General merchandise stores": "CES4245200001",
    "Air transportation": "CES4348100001",
    "Rail transportation": "CES4348200001",
    "Water transportation": "CES4348300001",
    "Truck transportation": "CES4348400001",
    "Transit and ground passenger transportation": "CES4348500001",
    "Pipeline transportation": "CES4348600001",
    "Warehousing and storage": "CES4349300001",
    "Motion picture and sound recording industries": "CES5051200001",
    "Broadcasting and telecommunications": "CES5051700001",
    "Securities, commodity contracts, and investments": "CES5552300001",
    "Insurance carriers and related activities": "CES5552400001",
    "Funds, trusts, and other financial vehicles": "CES5552500001",
    "Legal services": "CES6054110001",
    "Computer systems design and related services": "CES6054150001",
    "Management of companies and enterprises": "CES6055000001",
    "Administrative and support services": "CES6056100001",
    "Waste management and remediation services": "CES6056200001",
    "Educational services": "CES6561000001",
    "Ambulatory health care services": "CES6562100001",
    "Hospitals": "CES6562200001",
    "Nursing and residential care facilities": "CES6562300001",
    "Social assistance": "CES6562400001",
    "Amusements, gambling, and recreation industries": "CES7071300001",
    "Accommodation": "CES7072100001",
    "Food services and drinking places": "CES7072200001",
}

