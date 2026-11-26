# from src.config import DatabaseConfig

from src.brain.database.connection import Database
from src.brain.database.models import Base


# config = DatabaseConfig()

database = Database(config)

database.create_tables(Base)

print("Database tables created successfully.")
