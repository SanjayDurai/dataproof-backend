import sqlite3

con = sqlite3.connect("test_quality.db")
c = con.cursor()
c.execute("DROP TABLE IF EXISTS customers")
c.execute("""CREATE TABLE customers (
    customer_id INTEGER, email TEXT, balance REAL, signup_date TEXT, tier TEXT)""")

rows = []
for i in range(200):
    rows.append((
        i if i != 50 else 49,                       # one duplicate id
        "user@example.com" if i % 8 else "broken",  # some invalid emails
        100.0 + i if i % 11 else -25.0,             # some negative balances
        "2025-06-15" if i % 9 else "45-99-2025",    # some invalid dates
        "GOLD" if i % 2 else "gold",                # casing inconsistency
    ))
rows.append((201, None, 50.0, "2025-07-01", "SILVER"))  # null email

c.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", rows)
con.commit()
con.close()
print("Created test_quality.db with table 'customers' (201 rows)")