import sqlite3, os
p = os.path.abspath("test_quality.db")
print("PATH:", p)
con = sqlite3.connect(p)
tables = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
print("TABLES:", tables)