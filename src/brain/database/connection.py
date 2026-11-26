from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

class Database:

    def __init__(self, database_url):

        self.engine = create_engine(
            database_url,
            pool_pre_ping=True
        )

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            expire_on_commit=False
        )

    def create_tables(self, Base):
        Base.metadata.create_all(self.engine)

    def get_session(self):
        return self.SessionLocal()