"""
Shared data configuration for US-China Trade War analysis.
Industry classification and helper functions.
"""

import pandas as pd

industry_class = {
    # ===== Tradable industries (Treatment group: tradable = 1) =====

    # --- HIGH exposure (340B / 160B lists, 25% tariff, early trade war) ---
    'Computer and electronic products': (1, 'high'),
    'Electrical equipment, appliances, and components': (1, 'high'),
    'Machinery': (1, 'high'),
    'Motor vehicles, bodies and trailers, and parts': (1, 'high'),
    'Primary metals': (1, 'high'),
    'Fabricated metal products': (1, 'high'),

    # --- MEDIUM exposure (2000B list, later broader tariff coverage) ---
    'Furniture and related products': (1, 'medium'),
    'Plastics and rubber products': (1, 'medium'),
    'Nonmetallic mineral products': (1, 'medium'),
    'Textile mills and textile product mills': (1, 'medium'),
    'Apparel and leather and allied products': (1, 'medium'),
    'Paper products': (1, 'medium'),
    'Mining, except oil and gas': (1, 'medium'),

    # also widely covered in the 200B list
    'Chemical products': (1, 'medium'),
    'Other transportation equipment': (1, 'medium'),
    'Miscellaneous manufacturing': (1, 'medium'),

    # --- LOW exposure (minimal or indirect tariff exposure) ---
    'Farms': (1, 'low'),
    'Forestry, fishing, and related activities': (1, 'low'),
    'Oil and gas extraction': (1, 'low'),
    'Wood products': (1, 'low'),
    'Food and beverage and tobacco products': (1, 'low'),
    'Printing and related support activities': (1, 'low'),
    'Petroleum and coal products': (1, 'low'),

    # ===== NON-TRADABLE INDUSTRIES (Control group) =====
    'Support activities for mining': (0, None),
    'Utilities': (0, None),
    'Construction': (0, None),
    'Wholesale trade': (0, None),

    'Motor vehicle and parts dealers': (0, None),
    'Food and beverage stores': (0, None),
    'General merchandise stores': (0, None),
    'Other retail': (0, None),

    'Air transportation': (0, None),
    'Rail transportation': (0, None),
    'Water transportation': (0, None),
    'Truck transportation': (0, None),
    'Transit and ground passenger transportation': (0, None),
    'Pipeline transportation': (0, None),
    'Other transportation and support activities': (0, None),
    'Warehousing and storage': (0, None),

    'Publishing industries, except internet (includes software)': (0, None),
    'Motion picture and sound recording industries': (0, None),
    'Broadcasting and telecommunications': (0, None),
    'Data processing, internet publishing, and other information services': (0, None),

    'Federal Reserve banks, credit intermediation, and related activities': (0, None),
    'Securities, commodity contracts, and investments': (0, None),
    'Insurance carriers and related activities': (0, None),
    'Funds, trusts, and other financial vehicles': (0, None),

    'Housing': (0, None),
    'Other real estate': (0, None),
    'Rental and leasing services and lessors of intangible assets': (0, None),

    'Legal services': (0, None),
    'Computer systems design and related services': (0, None),
    'Miscellaneous professional, scientific, and technical services': (0, None),

    'Management of companies and enterprises': (0, None),
    'Administrative and support services': (0, None),
    'Waste management and remediation services': (0, None),

    'Educational services': (0, None),
    'Ambulatory health care services': (0, None),
    'Hospitals': (0, None),
    'Nursing and residential care facilities': (0, None),
    'Social assistance': (0, None),

    'Performing arts, spectator sports, museums, and related activities': (0, None),
    'Amusements, gambling, and recreation industries': (0, None),

    'Accommodation': (0, None),
    'Food services and drinking places': (0, None),

    'Other services, except government': (0, None),
}


def normalize_industry_name(name):
    if pd.isna(name):
        return ''
    s = str(name).strip()
    return ' '.join(s.split())


def build_industry_lookup():
    lookup = {}
    for name, val in industry_class.items():
        lookup[normalize_industry_name(name)] = val
    return lookup
