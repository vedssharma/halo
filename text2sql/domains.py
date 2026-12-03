"""The database domains. Training and evaluation use disjoint domains, so the eval measures transfer to schemas the
model never trained on."""

from text2sql.schema import (
    CITIES,
    Column,
    Domain,
    Table,
    cents,
    choice,
    date_after,
    date_between,
    flag,
    integer,
    nullable,
    person_name,
    real,
    word_pair,
)


def pk(name: str) -> Column:
    return Column(name, "INTEGER", "pk")


def fk(name: str, parent: str) -> Column:
    return Column(name, "INTEGER", "fk", references=parent)


def category(name: str, label: str, values: tuple[str, ...], weights: tuple[float, ...] | None = None) -> Column:
    return Column(name, "TEXT", "category", label, choice(values, weights), values=values)


def date(name: str, label: str, start: str = "2022-01-01", end: str = "2025-12-31") -> Column:
    return Column(name, "TEXT", "date", label, date_between(start, end))


def money(name: str, label: str, median: float, spread: float = 0.6) -> Column:
    return Column(name, "INTEGER", "money", label, cents(median, spread))


def yes_no(name: str, label: str, probability: float) -> Column:
    return Column(name, "INTEGER", "flag", label, flag(probability))


def person(name: str = "name", label: str = "name") -> Column:
    return Column(name, "TEXT", "name", label, person_name)


RETAIL = Domain(
    "retail",
    "an online store",
    (
        Table(
            "customers",
            "customer",
            "customers",
            (
                pk("customer_id"),
                person("full_name", "full name"),
                Column("city", "TEXT", "category", "city", choice(CITIES[:8]), values=tuple(CITIES[:8])),
                date("signup_date", "signup date", "2021-01-01", "2024-12-31"),
                yes_no("is_active", "active", 0.85),
                Column(
                    "email",
                    "TEXT",
                    "text",
                    "email",
                    nullable(lambda rng, row: f"user{rng.randint(100, 99999)}@mail.test", 0.1),
                    nulls=True,
                ),
            ),
            (60, 140),
        ),
        Table(
            "products",
            "product",
            "products",
            (
                pk("product_id"),
                Column(
                    "product_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Classic", "Ultra", "Eco", "Smart", "Mini", "Pro", "Daily", "Urban"),
                        (
                            "Kettle",
                            "Backpack",
                            "Lamp",
                            "Mug",
                            "Speaker",
                            "Jacket",
                            "Blender",
                            "Notebook",
                            "Charger",
                            "Desk",
                        ),
                    ),
                ),
                category("category", "category", ("Home", "Electronics", "Apparel", "Office", "Outdoors")),
                money("list_price", "list price", 40),
                Column("stock_qty", "INTEGER", "number", "stock quantity", integer(0, 400)),
            ),
            (25, 50),
        ),
        Table(
            "orders",
            "order",
            "orders",
            (
                pk("order_id"),
                fk("customer_id", "customers"),
                date("order_date", "order date", "2023-01-01", "2025-06-30"),
                category(
                    "status", "status", ("placed", "shipped", "delivered", "cancelled", "returned"), (1, 2, 6, 1, 0.6)
                ),
                money("total_amount", "order total", 70, 0.8),
            ),
            (200, 420),
        ),
        Table(
            "order_items",
            "order item",
            "order items",
            (
                pk("item_id"),
                fk("order_id", "orders"),
                fk("product_id", "products"),
                Column("quantity", "INTEGER", "number", "quantity", integer(1, 6)),
                money("unit_price", "unit price", 35),
            ),
            (400, 900),
        ),
    ),
)

LIBRARY = Domain(
    "library",
    "a public library network",
    (
        Table(
            "branches",
            "branch",
            "branches",
            (
                pk("branch_id"),
                Column(
                    "branch_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("North", "South", "Central", "Riverside", "Hillcrest", "Oak", "Harbor"),
                        ("Library", "Reading Room", "Branch"),
                    ),
                ),
                Column(
                    "district",
                    "TEXT",
                    "category",
                    "district",
                    choice(("Downtown", "Eastside", "Westside", "Uptown")),
                    values=("Downtown", "Eastside", "Westside", "Uptown"),
                ),
                date("opened_on", "opening date", "1960-01-01", "2015-12-31"),
            ),
            (6, 12),
        ),
        Table(
            "members",
            "member",
            "members",
            (
                pk("member_id"),
                fk("home_branch_id", "branches"),
                person(),
                category("membership_tier", "membership tier", ("basic", "plus", "family", "student")),
                Column("birth_year", "INTEGER", "number", "birth year", integer(1945, 2010)),
                yes_no("has_fines", "carrying unpaid fines", 0.2),
            ),
            (80, 180),
        ),
        Table(
            "books",
            "book",
            "books",
            (
                pk("book_id"),
                Column(
                    "title",
                    "TEXT",
                    "name",
                    "title",
                    word_pair(
                        ("The Silent", "A Distant", "Hidden", "Broken", "The Last", "Golden", "Winter", "Midnight"),
                        ("Harbor", "Garden", "Signal", "Archive", "River", "Orchard", "Letter", "Mountain", "Engine"),
                    ),
                ),
                category("genre", "genre", ("fiction", "mystery", "science", "history", "children", "poetry")),
                Column("publication_year", "INTEGER", "number", "publication year", integer(1950, 2025)),
                Column("page_count", "INTEGER", "number", "page count", integer(80, 900)),
            ),
            (60, 120),
        ),
        Table(
            "loans",
            "loan",
            "loans",
            (
                pk("loan_id"),
                fk("member_id", "members"),
                fk("book_id", "books"),
                date("loaned_on", "loan date", "2023-01-01", "2025-08-31"),
                Column(
                    "returned_on",
                    "TEXT",
                    "date",
                    "return date",
                    nullable(date_after("loaned_on", 1, 60), 0.18),
                    note="NULL while the book is still out",
                    nulls=True,
                ),
                money("late_fee", "late fee", 2, 0.9),
            ),
            (250, 500),
        ),
    ),
)

CLINIC = Domain(
    "clinic",
    "a group of outpatient clinics",
    (
        Table(
            "doctors",
            "doctor",
            "doctors",
            (
                pk("doctor_id"),
                person("doctor_name", "name"),
                category(
                    "specialty",
                    "specialty",
                    ("cardiology", "dermatology", "pediatrics", "orthopedics", "general practice"),
                ),
                Column("years_experience", "INTEGER", "number", "years of experience", integer(1, 35)),
                yes_no("accepts_new_patients", "accepting new patients", 0.7),
            ),
            (12, 25),
        ),
        Table(
            "patients",
            "patient",
            "patients",
            (
                pk("patient_id"),
                person("patient_name", "name"),
                Column("birth_date", "TEXT", "date", "birth date", date_between("1940-01-01", "2020-12-31")),
                category("insurance", "insurance plan", ("public", "private", "none")),
                Column(
                    "phone",
                    "TEXT",
                    "text",
                    "phone number",
                    nullable(lambda rng, row: f"555-{rng.randint(1000, 9999)}", 0.15),
                    nulls=True,
                ),
            ),
            (80, 160),
        ),
        Table(
            "appointments",
            "appointment",
            "appointments",
            (
                pk("appointment_id"),
                fk("patient_id", "patients"),
                fk("doctor_id", "doctors"),
                date("appointment_date", "appointment date", "2024-01-01", "2025-09-30"),
                category("outcome", "outcome", ("completed", "no-show", "cancelled"), (8, 1, 1.5)),
                Column("duration_minutes", "INTEGER", "number", "duration in minutes", integer(10, 90)),
                money("fee", "fee", 120),
            ),
            (250, 500),
        ),
    ),
)

AIRLINE = Domain(
    "airline",
    "a regional airline",
    (
        Table(
            "airports",
            "airport",
            "airports",
            (
                pk("airport_id"),
                Column(
                    "airport_code",
                    "TEXT",
                    "name",
                    "code",
                    lambda rng, row: "".join(rng.choice("ABCDEFGHJKLMNPRSTVWXZ") for _ in range(3)),
                ),
                Column("city", "TEXT", "category", "city", choice(CITIES), values=tuple(CITIES)),
                Column("runways", "INTEGER", "number", "number of runways", integer(1, 5)),
            ),
            (10, 16),
        ),
        Table(
            "flights",
            "flight",
            "flights",
            (
                pk("flight_id"),
                fk("origin_airport_id", "airports"),
                Column(
                    "flight_number", "TEXT", "name", "flight number", lambda rng, row: f"RA{rng.randint(100, 9999)}"
                ),
                date("departure_date", "departure date", "2024-01-01", "2025-10-31"),
                Column(
                    "delay_minutes",
                    "INTEGER",
                    "number",
                    "delay in minutes",
                    nullable(integer(0, 240), 0.1),
                    note="NULL when not yet reported",
                    nulls=True,
                ),
                category("aircraft", "aircraft type", ("A220", "A320", "E175", "737-800", "ATR72")),
                Column("seats", "INTEGER", "number", "seat count", integer(70, 190)),
            ),
            (120, 250),
        ),
        Table(
            "passengers",
            "passenger",
            "passengers",
            (
                pk("passenger_id"),
                person("full_name", "full name"),
                category("loyalty_status", "loyalty status", ("none", "silver", "gold", "platinum"), (6, 3, 1.5, 0.5)),
                Column(
                    "nationality",
                    "TEXT",
                    "category",
                    "nationality",
                    choice(("PT", "US", "JP", "KE", "CA", "PL", "FR", "KR")),
                    values=("PT", "US", "JP", "KE", "CA", "PL", "FR", "KR"),
                ),
            ),
            (100, 200),
        ),
        Table(
            "bookings",
            "booking",
            "bookings",
            (
                pk("booking_id"),
                fk("flight_id", "flights"),
                fk("passenger_id", "passengers"),
                category("cabin", "cabin", ("economy", "premium", "business"), (8, 2, 1)),
                money("fare", "fare", 180, 0.7),
                yes_no("checked_bag", "booked with a checked bag", 0.45),
                date("booked_on", "booking date", "2023-10-01", "2025-10-31"),
            ),
            (350, 700),
        ),
    ),
)

UNIVERSITY = Domain(
    "university",
    "a university registrar",
    (
        Table(
            "departments",
            "department",
            "departments",
            (
                pk("department_id"),
                Column(
                    "department_name",
                    "TEXT",
                    "name",
                    "name",
                    choice(
                        (
                            "Physics",
                            "History",
                            "Biology",
                            "Economics",
                            "Mathematics",
                            "Linguistics",
                            "Chemistry",
                            "Philosophy",
                            "Computer Science",
                            "Music",
                        )
                    ),
                ),
                Column(
                    "building",
                    "TEXT",
                    "category",
                    "building",
                    choice(("Hall A", "Hall B", "Annex", "Tower")),
                    values=("Hall A", "Hall B", "Annex", "Tower"),
                ),
                money("annual_budget", "annual budget", 900000, 0.4),
            ),
            (6, 10),
        ),
        Table(
            "students",
            "student",
            "students",
            (
                pk("student_id"),
                fk("major_department_id", "departments"),
                person(),
                Column("enrollment_year", "INTEGER", "number", "enrollment year", integer(2019, 2025)),
                category("residency", "residency status", ("in-state", "out-of-state", "international")),
                Column(
                    "gpa",
                    "REAL",
                    "number",
                    "GPA",
                    nullable(real(1.8, 4.0, 2), 0.08),
                    note="NULL for students without graded courses",
                    nulls=True,
                ),
            ),
            (120, 240),
        ),
        Table(
            "courses",
            "course",
            "courses",
            (
                pk("course_id"),
                fk("department_id", "departments"),
                Column(
                    "course_title",
                    "TEXT",
                    "name",
                    "title",
                    word_pair(
                        ("Intro to", "Advanced", "Topics in", "Seminar in", "Methods of"),
                        ("Data", "Ethics", "Optics", "Markets", "Genetics", "Rhetoric", "Algebra", "Harmony"),
                    ),
                ),
                Column("credits", "INTEGER", "number", "credits", choice((2, 3, 4))),
                category("level", "level", ("100", "200", "300", "400")),
            ),
            (30, 60),
        ),
        Table(
            "enrollments",
            "enrollment",
            "enrollments",
            (
                pk("enrollment_id"),
                fk("student_id", "students"),
                fk("course_id", "courses"),
                category("term", "term", ("2024-fall", "2025-spring", "2025-fall")),
                Column(
                    "grade_points",
                    "REAL",
                    "number",
                    "grade points",
                    nullable(choice((0.0, 1.0, 2.0, 2.3, 2.7, 3.0, 3.3, 3.7, 4.0)), 0.12),
                    note="NULL until graded",
                    nulls=True,
                ),
            ),
            (500, 900),
        ),
    ),
)

HOTEL = Domain(
    "hotel",
    "a small hotel chain",
    (
        Table(
            "hotels",
            "hotel",
            "hotels",
            (
                pk("hotel_id"),
                Column(
                    "hotel_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Grand", "Harbor", "Garden", "Summit", "Old Town", "Lakeside"),
                        ("Inn", "Hotel", "Suites", "Lodge"),
                    ),
                ),
                Column("city", "TEXT", "category", "city", choice(CITIES[5:13]), values=tuple(CITIES[5:13])),
                Column("star_rating", "INTEGER", "number", "star rating", integer(2, 5)),
            ),
            (8, 14),
        ),
        Table(
            "rooms",
            "room",
            "rooms",
            (
                pk("room_id"),
                fk("hotel_id", "hotels"),
                Column("room_number", "TEXT", "name", "room number", lambda rng, row: str(rng.randint(101, 950))),
                category("room_type", "room type", ("single", "double", "suite", "family")),
                money("nightly_rate", "nightly rate", 140, 0.4),
                yes_no("sea_view", "sea-view rooms", 0.25),
            ),
            (80, 160),
        ),
        Table(
            "guests",
            "guest",
            "guests",
            (
                pk("guest_id"),
                person("guest_name", "name"),
                Column(
                    "country",
                    "TEXT",
                    "category",
                    "country",
                    choice(("Portugal", "Spain", "Germany", "Japan", "Brazil", "Canada")),
                    values=("Portugal", "Spain", "Germany", "Japan", "Brazil", "Canada"),
                ),
                yes_no("is_member", "loyalty members", 0.3),
            ),
            (120, 220),
        ),
        Table(
            "stays",
            "stay",
            "stays",
            (
                pk("stay_id"),
                fk("room_id", "rooms"),
                fk("guest_id", "guests"),
                date("check_in", "check-in date", "2024-01-01", "2025-09-30"),
                Column("nights", "INTEGER", "number", "number of nights", integer(1, 12)),
                money("amount_paid", "amount paid", 450, 0.7),
                Column(
                    "review_score",
                    "INTEGER",
                    "number",
                    "review score",
                    nullable(integer(1, 10), 0.35),
                    note="1-10, NULL when the guest left no review",
                    nulls=True,
                ),
            ),
            (300, 600),
        ),
    ),
)

GYM = Domain(
    "gym",
    "a fitness club",
    (
        Table(
            "trainers",
            "trainer",
            "trainers",
            (
                pk("trainer_id"),
                person(),
                category("specialty", "specialty", ("strength", "yoga", "cycling", "boxing", "pilates")),
                Column("hourly_rate", "INTEGER", "money", "hourly rate", cents(45, 0.3)),
            ),
            (8, 15),
        ),
        Table(
            "members",
            "member",
            "members",
            (
                pk("member_id"),
                person("member_name", "name"),
                category("plan", "plan", ("monthly", "annual", "off-peak", "student")),
                date("joined_on", "join date", "2021-01-01", "2025-06-30"),
                yes_no("is_active", "active", 0.78),
            ),
            (100, 200),
        ),
        Table(
            "classes",
            "class",
            "classes",
            (
                pk("class_id"),
                fk("trainer_id", "trainers"),
                Column(
                    "class_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Morning", "Lunch", "Evening", "Weekend", "Power"),
                        ("Flow", "Spin", "HIIT", "Core", "Stretch", "Lift"),
                    ),
                ),
                date("class_date", "class date", "2025-01-01", "2025-09-30"),
                Column("capacity", "INTEGER", "number", "capacity", integer(8, 30)),
            ),
            (90, 160),
        ),
        Table(
            "attendance",
            "attendance record",
            "attendance records",
            (
                pk("attendance_id"),
                fk("class_id", "classes"),
                fk("member_id", "members"),
                Column(
                    "rating",
                    "INTEGER",
                    "number",
                    "rating",
                    nullable(integer(1, 5), 0.4),
                    note="1-5, NULL when not rated",
                    nulls=True,
                ),
            ),
            (500, 1000),
        ),
    ),
)

FOOD_DELIVERY = Domain(
    "food_delivery",
    "a food delivery service",
    (
        Table(
            "restaurants",
            "restaurant",
            "restaurants",
            (
                pk("restaurant_id"),
                Column(
                    "restaurant_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Golden", "Little", "Spicy", "Blue", "Happy", "Urban"),
                        ("Wok", "Taqueria", "Bistro", "Curry House", "Noodle Bar", "Pizzeria"),
                    ),
                ),
                category("cuisine", "cuisine", ("Chinese", "Mexican", "French", "Indian", "Japanese", "Italian")),
                Column("avg_prep_minutes", "INTEGER", "number", "average preparation time in minutes", integer(8, 45)),
            ),
            (15, 30),
        ),
        Table(
            "couriers",
            "courier",
            "couriers",
            (
                pk("courier_id"),
                person("courier_name", "name"),
                category("vehicle", "vehicle", ("bike", "scooter", "car")),
                yes_no("is_full_time", "full-time", 0.4),
            ),
            (20, 40),
        ),
        Table(
            "deliveries",
            "delivery",
            "deliveries",
            (
                pk("delivery_id"),
                fk("restaurant_id", "restaurants"),
                fk("courier_id", "couriers"),
                date("delivery_date", "delivery date", "2024-06-01", "2025-09-30"),
                money("order_value", "order value", 32, 0.5),
                money("tip", "tip", 4, 0.8),
                Column(
                    "delivery_minutes",
                    "INTEGER",
                    "number",
                    "delivery time in minutes",
                    nullable(integer(12, 75), 0.07),
                    note="NULL if the delivery was cancelled",
                    nulls=True,
                ),
            ),
            (400, 800),
        ),
    ),
)

CAR_RENTAL = Domain(
    "car_rental",
    "a car rental company",
    (
        Table(
            "locations",
            "location",
            "locations",
            (
                pk("location_id"),
                Column(
                    "location_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(("Airport", "Downtown", "Station", "Harbor", "Mall"), ("Desk", "Lot", "Office")),
                ),
                Column(
                    "region",
                    "TEXT",
                    "category",
                    "region",
                    choice(("north", "south", "east", "west")),
                    values=("north", "south", "east", "west"),
                ),
            ),
            (8, 14),
        ),
        Table(
            "vehicles",
            "vehicle",
            "vehicles",
            (
                pk("vehicle_id"),
                fk("home_location_id", "locations"),
                Column(
                    "plate",
                    "TEXT",
                    "name",
                    "plate",
                    lambda rng, row: (
                        f"{rng.randint(10, 99)}-{rng.choice('ABCDEFGHJK')}{rng.choice('LMNPRSTUVW')}-{rng.randint(10, 99)}"
                    ),
                ),
                category("vehicle_class", "class", ("compact", "sedan", "suv", "van", "electric")),
                Column("model_year", "INTEGER", "number", "model year", integer(2016, 2025)),
                Column("odometer_km", "INTEGER", "number", "odometer reading in km", integer(2000, 180000)),
            ),
            (60, 120),
        ),
        Table(
            "customers",
            "customer",
            "customers",
            (
                pk("customer_id"),
                person("customer_name", "name"),
                Column(
                    "license_country",
                    "TEXT",
                    "category",
                    "license country",
                    choice(("DE", "FR", "US", "UK", "IT", "NL")),
                    values=("DE", "FR", "US", "UK", "IT", "NL"),
                ),
                yes_no("is_corporate", "corporate accounts", 0.25),
            ),
            (100, 200),
        ),
        Table(
            "rentals",
            "rental",
            "rentals",
            (
                pk("rental_id"),
                fk("vehicle_id", "vehicles"),
                fk("customer_id", "customers"),
                date("pickup_date", "pickup date", "2024-01-01", "2025-09-30"),
                Column("days", "INTEGER", "number", "rental length in days", integer(1, 21)),
                money("total_charge", "total charge", 260, 0.7),
                yes_no("damage_reported", "flagged for damage", 0.08),
            ),
            (350, 700),
        ),
    ),
)

STREAMING = Domain(
    "streaming",
    "a video streaming service",
    (
        Table(
            "subscribers",
            "subscriber",
            "subscribers",
            (
                pk("subscriber_id"),
                person("display_name", "display name"),
                category("plan", "plan", ("basic", "standard", "premium")),
                Column(
                    "country",
                    "TEXT",
                    "category",
                    "country",
                    choice(("US", "BR", "IN", "DE", "JP", "MX")),
                    values=("US", "BR", "IN", "DE", "JP", "MX"),
                ),
                date("subscribed_on", "subscription date", "2020-01-01", "2025-06-30"),
                yes_no("auto_renew", "on auto-renew", 0.7),
            ),
            (120, 220),
        ),
        Table(
            "titles",
            "title",
            "titles",
            (
                pk("title_id"),
                Column(
                    "title_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Echoes of", "Return to", "Inside", "Beyond", "Secrets of"),
                        ("Avalon", "the Deep", "Neon City", "Saturn", "the Valley", "Midnight"),
                    ),
                ),
                category("genre", "genre", ("drama", "comedy", "documentary", "thriller", "animation")),
                Column("runtime_minutes", "INTEGER", "number", "runtime in minutes", integer(22, 180)),
                Column("release_year", "INTEGER", "number", "release year", integer(1990, 2025)),
            ),
            (50, 100),
        ),
        Table(
            "views",
            "viewing session",
            "viewing sessions",
            (
                pk("view_id"),
                fk("subscriber_id", "subscribers"),
                fk("title_id", "titles"),
                date("watched_on", "watch date", "2024-06-01", "2025-09-30"),
                Column("minutes_watched", "INTEGER", "number", "minutes watched", integer(1, 180)),
                category("device", "device", ("tv", "phone", "tablet", "web")),
            ),
            (500, 1000),
        ),
        Table(
            "payments",
            "payment",
            "payments",
            (
                pk("payment_id"),
                fk("subscriber_id", "subscribers"),
                date("paid_on", "payment date", "2024-01-01", "2025-09-30"),
                money("amount", "amount", 12, 0.3),
                yes_no("refunded", "refunded", 0.05),
            ),
            (300, 600),
        ),
    ),
)

REAL_ESTATE = Domain(
    "real_estate",
    "a real estate agency",
    (
        Table(
            "agents",
            "agent",
            "agents",
            (
                pk("agent_id"),
                person("agent_name", "name"),
                category("office", "office", ("Central", "Coastal", "Suburban")),
                Column(
                    "commission_rate",
                    "REAL",
                    "number",
                    "commission rate",
                    real(1.5, 4.0, 2),
                    note="a percentage: 2.5 means 2.5%",
                ),
            ),
            (10, 18),
        ),
        Table(
            "properties",
            "property",
            "properties",
            (
                pk("property_id"),
                fk("listing_agent_id", "agents"),
                Column(
                    "address",
                    "TEXT",
                    "name",
                    "address",
                    lambda rng, row: (
                        f"{rng.randint(1, 400)} {rng.choice(('Elm', 'Bay', 'Pine', 'Cedar', 'Mill', 'King'))} {rng.choice(('St', 'Ave', 'Rd', 'Ln'))}"
                    ),
                ),
                category("property_type", "property type", ("apartment", "house", "townhouse", "studio")),
                Column("bedrooms", "INTEGER", "number", "number of bedrooms", integer(0, 6)),
                Column("area_sqm", "INTEGER", "number", "floor area in square meters", integer(25, 400)),
                money("asking_price", "asking price", 420000, 0.5),
                date("listed_on", "listing date", "2023-01-01", "2025-08-31"),
            ),
            (100, 200),
        ),
        Table(
            "offers",
            "offer",
            "offers",
            (
                pk("offer_id"),
                fk("property_id", "properties"),
                date("offered_on", "offer date", "2023-02-01", "2025-09-30"),
                money("offer_amount", "offer amount", 400000, 0.5),
                category("status", "status", ("pending", "accepted", "rejected", "withdrawn"), (2, 1, 4, 1)),
                yes_no("is_cash", "all-cash offers", 0.2),
            ),
            (250, 500),
        ),
    ),
)

EVENTS = Domain(
    "events",
    "a conference organizer",
    (
        Table(
            "venues",
            "venue",
            "venues",
            (
                pk("venue_id"),
                Column(
                    "venue_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Riverside", "Metro", "Pavilion", "Summit", "Harbor"), ("Hall", "Center", "Forum", "Arena")
                    ),
                ),
                Column("city", "TEXT", "category", "city", choice(CITIES[10:18]), values=tuple(CITIES[10:18])),
                Column("capacity", "INTEGER", "number", "capacity", integer(150, 5000)),
            ),
            (8, 14),
        ),
        Table(
            "conferences",
            "conference",
            "conferences",
            (
                pk("conference_id"),
                fk("venue_id", "venues"),
                Column(
                    "conference_name",
                    "TEXT",
                    "name",
                    "name",
                    word_pair(
                        ("Data", "Cloud", "Health", "Design", "Climate", "Robotics"),
                        ("Summit", "Expo", "Forum", "Days", "Week"),
                    ),
                ),
                category("topic", "topic", ("tech", "health", "design", "science", "business")),
                date("start_date", "start date", "2024-01-01", "2025-12-31"),
                money("ticket_price", "ticket price", 350, 0.5),
            ),
            (40, 80),
        ),
        Table(
            "attendees",
            "attendee",
            "attendees",
            (
                pk("attendee_id"),
                person("attendee_name", "name"),
                Column(
                    "company_size",
                    "TEXT",
                    "category",
                    "company size",
                    choice(("1-10", "11-100", "101-1000", "1000+")),
                    values=("1-10", "11-100", "101-1000", "1000+"),
                ),
                Column(
                    "job_title",
                    "TEXT",
                    "text",
                    "job title",
                    nullable(choice(("Engineer", "Manager", "Researcher", "Founder", "Analyst")), 0.2),
                    nulls=True,
                ),
            ),
            (150, 300),
        ),
        Table(
            "registrations",
            "registration",
            "registrations",
            (
                pk("registration_id"),
                fk("conference_id", "conferences"),
                fk("attendee_id", "attendees"),
                date("registered_on", "registration date", "2023-09-01", "2025-11-30"),
                category("ticket_type", "ticket type", ("standard", "early-bird", "student", "vip"), (5, 3, 1.5, 0.5)),
                money("amount_paid", "amount paid", 300, 0.6),
                yes_no("checked_in", "checked in", 0.75),
            ),
            (500, 900),
        ),
    ),
)

TRAIN_DOMAINS = (RETAIL, LIBRARY, CLINIC, AIRLINE, UNIVERSITY, HOTEL, GYM, FOOD_DELIVERY)
EVAL_DOMAINS = (CAR_RENTAL, STREAMING, REAL_ESTATE, EVENTS)
DOMAINS = {d.name: d for d in TRAIN_DOMAINS + EVAL_DOMAINS}
