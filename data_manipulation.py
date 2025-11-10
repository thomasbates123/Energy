import pandas as pd
import sqlite3
import os
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GermanyEnergyDataProcessor:
    """
    A comprehensive class to process German energy market data and save to SQL database
    """
    
    def __init__(self, db_name='germany_energy_data.db'):
        self.db_name = db_name
        self.conn = None
        self.data_files = {
            'actual_consumption': 'Actual_consumption_202311110000_202511120100_Quarterhour.csv',
            'actual_generation': 'Actual_generation_202510310100_202511110100_Quarterhour.csv',
            'day_ahead_prices': 'Day-ahead_prices_202311110000_202511120100_Quarterhour (1).csv',
            'balancing_energy': 'Balancing_energy_202311110000_202511120100_Quarterhour_Month.csv'
        }
        
    def connect_db(self):
        """Create database connection"""
        try:
            self.conn = sqlite3.connect(self.db_name)
            logger.info(f"Connected to database: {self.db_name}")
        except Exception as e:
            logger.error(f"Error connecting to database: {e}")
            raise
    
    def close_db(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")
    
    def read_csv_robust(self, filename):
        """
        Robust CSV reading with error handling and data cleaning
        """
        if not os.path.exists(filename):
            logger.warning(f"File not found: {filename}")
            return None
            
        logger.info(f"Reading file: {filename}")
        
        try:
            # First attempt: standard read
            df = pd.read_csv(
                filename,
                sep=';',
                on_bad_lines='skip',
                engine='python',
                encoding='utf-8'
            )
            
            # Clean column names
            df.columns = df.columns.str.strip()
            
            # Convert date columns to datetime
            if 'Start date' in df.columns:
                df['Start date'] = pd.to_datetime(df['Start date'], format='%b %d, %Y %I:%M %p', errors='coerce')
            if 'End date' in df.columns:
                df['End date'] = pd.to_datetime(df['End date'], format='%b %d, %Y %I:%M %p', errors='coerce')
            
            # Clean numeric columns (remove commas and convert to float)
            numeric_columns = df.select_dtypes(include=['object']).columns
            for col in numeric_columns:
                if col not in ['Start date', 'End date']:
                    # Replace commas with dots for decimal separation
                    df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
                    # Replace '-' with NaN
                    df[col] = df[col].replace('-', pd.NA)
                    # Convert to numeric
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            logger.info(f"Successfully loaded {len(df)} rows from {filename}")
            return df
            
        except Exception as e:
            logger.error(f"Error reading {filename}: {e}")
            return None
    
    def clean_table_name(self, name):
        """Clean table name for SQL compatibility"""
        return name.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')
    
    def save_to_sql(self, df, table_name, if_exists='replace'):
        """Save DataFrame to SQL database"""
        if df is None or df.empty:
            logger.warning(f"No data to save for table: {table_name}")
            return
            
        try:
            clean_name = self.clean_table_name(table_name)
            df.to_sql(clean_name, self.conn, if_exists=if_exists, index=False)
            logger.info(f"Saved {len(df)} rows to table: {clean_name}")
            
            # Create index on date columns for better query performance
            if 'Start date' in df.columns:
                cursor = self.conn.cursor()
                cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_{clean_name}_start_date ON {clean_name}("Start date")')
                self.conn.commit()
                
        except Exception as e:
            logger.error(f"Error saving to SQL table {table_name}: {e}")
    
    def process_all_files(self):
        """Process all CSV files and save to database"""
        self.connect_db()
        
        try:
            for data_type, filename in self.data_files.items():
                logger.info(f"Processing {data_type}...")
                df = self.read_csv_robust(filename)
                
                if df is not None:
                    # Save to SQL
                    self.save_to_sql(df, data_type)
                    
                    # Print basic statistics
                    print(f"\n=== {data_type.upper()} STATISTICS ===")
                    print(f"Shape: {df.shape}")
                    print(f"Date range: {df['Start date'].min()} to {df['Start date'].max()}")
                    print(f"Columns: {list(df.columns)}")
                    print("\nFirst 3 rows:")
                    print(df.head(3))
                    
        finally:
            self.close_db()
    
    def create_summary_tables(self):
        """Create summary and analysis tables"""
        self.connect_db()
        
        try:
            cursor = self.conn.cursor()
            
            # Create a comprehensive view joining all data
            cursor.execute("""
                CREATE VIEW IF NOT EXISTS energy_overview AS
                SELECT 
                    ac."Start date",
                    ac."End date",
                    ac."grid load [MWh] Original resolutions" as grid_load_mwh,
                    ac."Residual load [MWh] Original resolutions" as residual_load_mwh,
                    dap."Germany/Luxembourg [€/MWh] Original resolutions" as price_eur_mwh
                FROM actual_consumption ac
                LEFT JOIN day_ahead_prices dap ON ac."Start date" = dap."Start date"
                WHERE ac."Start date" IS NOT NULL
                ORDER BY ac."Start date"
            """)
            
            self.conn.commit()
            logger.info("Created energy_overview view")
            
        except Exception as e:
            logger.error(f"Error creating summary tables: {e}")
        finally:
            self.close_db()

# Main execution
if __name__ == "__main__":
    processor = GermanyEnergyDataProcessor()
    
    print("🔋 Germany Energy Data Processor Starting...")
    print("=" * 50)
    
    # Process all files
    processor.process_all_files()
    
    # Create summary tables
    processor.create_summary_tables()
    
    print("\n✅ Processing complete!")
    print(f"📊 Data saved to: {processor.db_name}")
    print("\nTo query the data, you can use:")
    print("import sqlite3")
    print(f"conn = sqlite3.connect('{processor.db_name}')")
    print("df = pd.read_sql('SELECT * FROM energy_overview LIMIT 10', conn)")

    