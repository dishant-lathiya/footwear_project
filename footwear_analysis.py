import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sns.set(style='whitegrid')

DATA_PATH = Path('data') / 'footwear_sales_sample_100.csv'


def load_and_clean(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path, encoding='utf-8', low_memory=False)
    # remove currency symbols, percent signs and convert columns to numeric where appropriate
    def try_numeric(s: pd.Series) -> pd.Series:
        return pd.to_numeric(
            s.astype(str).str.replace(r"[₹,% ]", "", regex=True), errors='coerce'
        )

    for col in df.columns:
        if df[col].dtype == object:
            cleaned = try_numeric(df[col])
            # if there are any non-NA values after conversion we assume the column is numeric
            if cleaned.notna().any():
                df[col] = cleaned
    return df


def univariate_eda(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        sns.histplot(df[col].dropna(), kde=True, bins=30)
        plt.title(f'Histogram of {col}')
        plt.subplot(1, 2, 2)
        sns.boxplot(x=df[col])
        plt.title(f'Boxplot of {col}')
        plt.tight_layout()
        plt.savefig(f'plots/univariate_{col}.png')
        plt.close()


def bivariate_eda(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) >= 2:
        # scatterplots for each pair
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                x, y = num_cols[i], num_cols[j]
                plt.figure(figsize=(6, 4))
                sns.scatterplot(data=df, x=x, y=y, alpha=0.5)
                plt.title(f'{x} vs {y}')
                plt.savefig(f'plots/bivariate_{x}_vs_{y}.png')
                plt.close()

        # correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm')
        plt.title('Correlation matrix')
        plt.savefig('plots/correlation_matrix.png')
        plt.close()


def multivariate_summary(df: pd.DataFrame):
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not cat_cols or not num_cols:
        print("need both categorical and numerical columns for multivariate summary")
        return
    metric = num_cols[0]
    groups = cat_cols[:2]
    ag = df.groupby(groups)[metric].sum().reset_index().sort_values(metric, ascending=False)
    print(ag.head(10))
    plt.figure(figsize=(10, 5))
    sns.barplot(data=ag.head(10), x=groups[-1], y=metric)
    plt.xticks(rotation=45)
    plt.savefig('plots/multivariate_summary.png')
    plt.close()

    if len(num_cols) > 1:
        sns_pairplot = sns.pairplot(df[num_cols].dropna().sample(n=min(500, len(df))))
        sns_pairplot.savefig('plots/pairplot.png')
        plt.close()


def missing_outliers(df: pd.DataFrame):
    miss = df.isnull().sum().sort_values(ascending=False)
    print("Missing values:\n", miss[miss > 0])

    df2 = df.copy()
    ncols = df2.select_dtypes(include=[np.number]).columns
    ccols = df2.select_dtypes(exclude=[np.number]).columns
    for c in ncols:
        if df2[c].isnull().any():
            df2[c].fillna(df2[c].median(), inplace=True)
    for c in ccols:
        if df2[c].isnull().any():
            df2[c].fillna(df2[c].mode().iloc[0], inplace=True)
    print("Imputed missing values (numeric->median, categorical->mode)")

    def out_iqr(series: pd.Series) -> pd.Series:
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return series[(series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)]

    for c in ncols:
        o = out_iqr(df[c].dropna())
        print(f"{c} outliers: {o.shape[0]}")
        if o.shape[0] > 0:
            plt.figure()
            sns.boxplot(df[c].dropna())
            plt.title(c)
            plt.savefig(f'plots/outlier_{c}.png')
            plt.close()


def distribution_stats(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        s = df[c].dropna()
        print('---', c, '---')
        print('mean', s.mean(), 'median', s.median(), 'std', s.std())
        print('skew', s.skew(), 'kurtosis', s.kurtosis())
        try:
            stat, p = stats.shapiro(s.sample(n=min(5000, len(s))))
            print('Shapiro p', p)
        except Exception as e:
            print('Shapiro skipped', e)


def regression_example(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        print('not enough numeric columns for regression')
        return
    # use last numeric column as target for illustration
    target = num_cols[-1]
    features = num_cols[:-1]
    X = df[features].fillna(0)
    y = df[target].fillna(0)
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    for f in features:
        mi = LinearRegression(); mi.fit(Xtr[[f]], ytr)
        yh = mi.predict(Xte[[f]])
        print(f"SimpleLR({f}) R2", r2_score(yte, yh), "MSE", mean_squared_error(yte, yh))
    mm = LinearRegression(); mm.fit(Xtr, ytr)
    yh2 = mm.predict(Xte)
    print('Multiple R2', r2_score(yte, yh2), 'MSE', mean_squared_error(yte, yh2))
    print('coef', dict(zip(features, mm.coef_)))


if __name__ == '__main__':
    df = load_and_clean(DATA_PATH)
    print(df.head())
    univariate_eda(df)
    bivariate_eda(df)
    multivariate_summary(df)
    missing_outliers(df)
    distribution_stats(df)
    regression_example(df)
