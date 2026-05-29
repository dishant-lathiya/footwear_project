import pandas as pd
from sqlalchemy import create_engine

def main():
    df = pd.read_csv('data/footwear_sales_sample_100.csv')
    engine = create_engine('sqlite:///footwear_sales_sample_100.db')
    df.to_sql('harvest', engine, if_exists='replace', index=False)
    print('Database created: footwear_sales_sample_100.db with table harvest')

if __name__ == '__main__':
    main()
